"""Build conforming quadrilateral disks on a painted, curved surface."""

from collections import defaultdict, deque
from math import pi, sqrt

import bmesh
import numpy as np
from mathutils.geometry import delaunay_2d_cdt
from mathutils.bvhtree import BVHTree

from .bands import (
    painted_axis,
    strip_sides,
    strip_counts,
    taper_tip,
    polar_grid,
    taper_grid,
)
from . import progress
from .caps import cap_plane, cap_start
from .bridge import GUIDE, edge_key
from .charts import (
    components,
    curvature_spacing,
    cycle,
    harmonic_core,
    region_labels,
    UnsupportedChart,
)


def distances(start, group, neighbors):
    pending = deque([start])
    dist = {start: 0}
    while pending:
        face = pending.popleft()
        for other in neighbors[face]:
            if other in group and other not in dist:
                pending.append(other)
                dist[other] = dist[face] + 1
    return dist


def uv_boundaries(mesh, edge_uses):
    """Find UV islands and open cuts that warrant a geometric edge chain."""
    locked = set()
    for uv in mesh.uv_layers:
        adjacent = defaultdict(list)
        candidate = []
        for edge, uses in edge_uses.items():
            if len(uses) != 2:
                continue
            (a, l, r), (b, s, t) = uses
            error = max(
                (uv.uv[l].vector - uv.uv[t].vector).length,
                (uv.uv[r].vector - uv.uv[s].vector).length,
            )
            if error > 1e-5 or mesh.edges[edge].use_seam:
                candidate.append((edge, a, b, error))
            else:
                adjacent[a].append(b)
                adjacent[b].append(a)
        if not candidate:
            continue
        island = {
            face: i
            for i, group in enumerate(components(range(len(mesh.polygons)), adjacent))
            for face in group
        }
        spans = {}
        for edge, a, b, error in candidate:
            if island[a] != island[b] or mesh.edges[edge].use_seam:
                locked.add(edge)
                continue
            # Transferred corner UVs can differ slightly inside one island.
            # Compare with the local UV footprint, independent of UV tile scale.
            for face in (a, b):
                if face not in spans:
                    ring = [uv.uv[l].vector for l in mesh.polygons[face].loop_indices]
                    spans[face] = max(
                        (x - y).length for x, y in zip(ring, ring[1:] + ring[:1])
                    )
            if error > 0.02 * max(spans[a], spans[b]):
                locked.add(edge)
    return locked


def patch_network(mesh, options, target):
    labels = region_labels(mesh)
    faces = list(mesh.polygons)
    crease = mesh.attributes.get("crease_edge")
    guide = mesh.attributes.get(GUIDE)
    uses = defaultdict(list)
    neighbors = defaultdict(list)
    constrained = {}
    angle_cuts = {}
    for f in faces:
        corners = list(f.loop_indices)
        for l, r in zip(corners, corners[1:] + corners[:1]):
            uses[mesh.loops[l].edge_index].append((f.index, l, r))
    uv_cuts = uv_boundaries(mesh, uses)
    # Treat isolated steep facets on a sculpt as relief. A separating
    # dihedral between coherent sheets remains a chart boundary.
    smooth_neighbors = defaultdict(list)
    for adj in uses.values():
        if len(adj) == 2:
            a, b = (entry[0] for entry in adj)
            if faces[a].normal.dot(faces[b].normal) >= 0.70710678:
                smooth_neighbors[a].append(b)
                smooth_neighbors[b].append(a)
    sheets = list(components(range(len(faces)), smooth_neighbors))
    sheet = {f: i for i, g in enumerate(sheets) for f in g}
    target_area = sum(f.area for f in faces) / max(1, target)
    # An isolated one-to-three-face facet also needs room for a transition
    # row. Its target footprint must cover roughly a 3 by 3 grid.
    resolved = {
        i
        for i, g in enumerate(sheets)
        if sum(faces[f].area for f in g) >= (4 if len(g) >= 4 else 9) * target_area
    }
    for edge in mesh.edges:
        adj = uses[edge.index]
        if not adj:
            continue
        flags = (
            edge.use_seam,
            edge.use_edge_sharp,
            crease.data[edge.index].value if crease else 0.0,
            guide.data[edge.index].value if guide else False,
        )
        locked = any(flags) or len(adj) != 2
        if len(adj) == 2:
            (a, l, r), (b, s, t) = adj
            if mesh.loops[l].vertex_index != mesh.loops[t].vertex_index:
                raise UnsupportedChart("The source has inconsistent winding")
            locked |= edge.index in uv_cuts
            angular = (
                options.hard_edges
                and sheet[a] != sheet[b]
                and sheet[a] in resolved
                and sheet[b] in resolved
            )
            if options.normals:
                locked |= any(
                    (
                        mesh.corner_normals[i].vector - mesh.corner_normals[j].vector
                    ).length_squared
                    > 1e-8
                    for i, j in ((l, t), (r, s))
                )
            material = (
                options.materials and faces[a].material_index != faces[b].material_index
            )
            if material:
                locked |= any(
                    mesh.materials.find(f"Face Set {labels[f]}")
                    != faces[f].material_index
                    for f in (a, b)
                )
            if not material and labels[a] == labels[b] and not angular:
                neighbors[a].append(b)
                neighbors[b].append(a)
                if not locked:
                    continue
            elif angular and not locked and not material and labels[a] == labels[b]:
                angle_cuts[edge_key(*edge.vertices)] = (a, b)
                continue
        constrained[edge_key(*edge.vertices)] = (bool(locked), flags)

    # Split annuli and pinched regions into disks. Every
    # artificial cut is a shared curve, so adjacent grids weld identically.
    pending = list(components(range(len(faces)), neighbors))
    component = {i: j for j, g in enumerate(pending) for i in g}
    for key, (a, b) in angle_cuts.items():
        if component[a] == component[b]:
            neighbors[a].append(b)
            neighbors[b].append(a)
        else:
            constrained[key] = (True, (False, False, 0.0, False))
    patches = []
    while pending:
        group = pending.pop()
        verts = set()
        edges = set()
        perimeter = []
        for i in group:
            f = faces[i]
            verts.update(f.vertices)
            for l in f.loop_indices:
                ei = mesh.loops[l].edge_index
                edges.add(ei)
                adj = uses[ei]
                if len(adj) == 1 or any(entry[0] not in group for entry in adj):
                    j = f.loop_start + (l - f.loop_start + 1) % f.loop_total
                    perimeter.append(
                        (mesh.loops[l].vertex_index, mesh.loops[j].vertex_index)
                    )
        disk = len(verts) - len(edges) + len(group) == 1
        if disk:
            try:
                rim = cycle(perimeter)
            except UnsupportedChart:
                disk = False
        if disk:
            patches.append((sorted(group), rim))
            continue
        seed = min(group)
        a = max(distances(seed, group, neighbors).items(), key=lambda x: (x[1], x[0]))[
            0
        ]
        da = distances(a, group, neighbors)
        b = max(da, key=lambda i: (da[i], i))
        db = distances(b, group, neighbors)
        first = {i for i in group if da[i] <= db[i]}
        if not first or first == group:
            raise UnsupportedChart("Cannot divide a degenerate surface patch")
        for part in (first, group - first):
            pending.extend(components(part, neighbors))
    return patches, constrained


def disk_embedding(points, triangles, rim, boundary_uv=None):
    """Positive-weight harmonic map of a triangulated disk with a convex rim."""
    delta = np.diff(points[np.r_[rim, rim[0]]], axis=0)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(delta, axis=1))]
    if arc[-1] <= 1e-14 or np.any(np.diff(arc) <= 1e-14):
        raise UnsupportedChart("A boundary has zero-length edges")
    arc /= arc[-1]
    angle = 2 * pi * arc[:-1]
    uv = np.zeros((len(points), 2))
    uv[rim] = np.column_stack((np.cos(angle), np.sin(angle))) if boundary_uv is None else boundary_uv
    free = np.ones(len(points), dtype=bool)
    free[rim] = False
    sides = np.unique(
        np.sort(
            np.concatenate(
                (triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]])
            ),
            axis=1,
        ),
        axis=0,
    )
    a, b = np.concatenate((sides, sides[:, ::-1])).T
    # Symmetric inverse-length weights limit parameter stretch on irregular input.
    weight = 1 / np.maximum(1e-10, np.linalg.norm(points[a] - points[b], axis=1))
    total = np.bincount(a, weight, minlength=len(points))

    def apply(x):
        return total * x - np.bincount(a, weight * x[b], minlength=len(points))

    for j in range(2):
        x = uv[:, j].copy()
        residual = -apply(x)
        residual[~free] = 0
        direction = residual / total
        dot = residual @ direction
        for _ in range(min(len(points), 2000)):
            if dot < 1e-20:
                break
            step = apply(direction)
            alpha = dot / max(1e-30, direction @ step)
            x += alpha * direction
            residual -= alpha * step
            residual[~free] = 0.0
            z = residual / total
            new_dot = residual @ z
            direction = z + (new_dot / dot) * direction
            dot = new_dot
        uv[:, j] = x
    return uv


def arc_network(patches, constrained):
    owners = defaultdict(list)
    adj = defaultdict(list)
    for i, (_, rim) in enumerate(patches):
        for a, b in zip(rim, rim[1:] + rim[:1]):
            owners[edge_key(a, b)].append(i)
    for key, pair in owners.items():
        a, b = key
        tag = (tuple(sorted(pair)), constrained.get(key))
        adj[a].append((b, tag))
        adj[b].append((a, tag))
    stops = {i for i, n in adj.items() if len(n) != 2 or n[0][1] != n[1][1]}
    internal_ends = {v for edge in constrained if edge not in owners for v in edge}
    stops.update(internal_ends.intersection(adj))
    remaining = set(owners)
    curves = []

    def trace(a, b):
        chain = [a]
        while edge_key(a, b) in remaining:
            remaining.remove(edge_key(a, b))
            chain.append(b)
            if b in stops:
                break
            other = next(i for i, _ in adj[b] if i != a)
            a, b = b, other
        curves.append(chain)

    for a in sorted(stops):
        for b, _ in sorted(adj[a], key=lambda t: t[0]):
            if edge_key(a, b) in remaining:
                trace(a, b)
    while remaining:
        trace(*min(remaining))
    by_edge = {
        edge_key(a, b): i for i, c in enumerate(curves) for a, b in zip(c, c[1:])
    }
    return curves, by_edge


def grid_shape(n):
    w = max(1, n // 4)
    return w, n // 2 - w


def embed_features(cells, parameters, uv, index, features, xyz, points, marks, lift):
    """Cut only the grid cells crossed by interior seams or creases."""
    if not features:
        return [list(f) for f in cells]
    existing = list(parameters)
    local = {v: i for i, v in enumerate(existing)}
    coords = [tuple(parameters[v]) for v in existing]
    orig = {}
    for edge in features:
        for v in edge:
            if v not in orig:
                orig[v] = len(coords)
                coords.append(tuple(uv[index[v]]))
    edges = [(orig[a], orig[b]) for a, b in features]
    originals = list(features)
    faces = [[local[v] for v in f] for f in cells]
    positions, segments, triangles, orig_v, orig_e, orig_f = delaunay_2d_cdt(
        coords, edges, faces, 0, 1e-9, True
    )
    ids = {}
    for i, (p, source) in enumerate(zip(positions, orig_v)):
        previous = next((j for j in source if j < len(existing)), None)
        if previous is not None:
            ids[i] = existing[previous]
        else:
            ids[i] = len(points)
            points.append(lift((p.x, p.y, 0)))
            parameters[ids[i]] = np.array(p)
    for (a, b), src in zip(segments, orig_e):
        mark = next((j for j in src if j < len(edges)), None)
        if mark is None:
            continue
        v, w = originals[mark]
        delta = uv[index[w]] - uv[index[v]]
        for k in (a, b):
            t = np.clip(
                (parameters[ids[k]] - uv[index[v]]) @ delta / max(delta @ delta, 1e-30),
                0,
                1,
            )
            points[ids[k]] = (1 - t) * xyz[v] + t * xyz[w]
        marks[edge_key(ids[a], ids[b])] = features[(v, w)]
    groups = defaultdict(list)
    for triangle, owners in zip(triangles, orig_f):
        if owners:
            groups[owners[0]].append([ids[i] for i in triangle])
    result = []
    for i, cell in enumerate(cells):
        pieces = groups[i]
        if len(pieces) == 2 and set(cell) == set(v for f in pieces for v in f):
            diagonal = set(pieces[0]) & set(pieces[1])
            if len(diagonal) == 2 and edge_key(*diagonal) not in marks:
                result.append(list(cell))
                continue
        result.extend(pieces)
    return result


def fit_grid_budget(plan, target, fixed=()):
    """Change core dimensions at fixed perimeter; every border row stays connected."""
    total, counts, shapes = plan
    excess = total - target
    if excess <= 0 or excess > min(160, max(16, target // 25)):
        return plan
    # With width+height fixed, trading k columns for k rows removes
    # k*(height-width+k) faces. Prefer the smallest relative shape change.
    choices = {0: (0.0, [])}
    for i, (width, height, _) in enumerate(shapes):
        if i in fixed:
            continue
        updated = dict(choices)
        for k in range(1, width):
            if (height + k) > 1.5 * (width - k):
                break
            saving = k * (height - width + k)
            if saving > excess:
                break
            for n, (penalty, changes) in choices.items():
                new_n = n + saving
                new_penalty = penalty + (k / width) ** 2
                if new_n <= excess and (
                    new_n not in updated or new_penalty < updated[new_n][0]
                ):
                    updated[new_n] = (new_penalty, changes + [(i, k)])
        choices = updated
    saved = max(choices)
    adjusted = list(shapes)
    for i, k in choices[saved][1]:
        w, h, rows = shapes[i]
        adjusted[i] = (w - k, h + k, rows)
    return total - saved, counts, adjusted


def strip_quality(grid):
    """Rank valid strips by corner angle and cell stretch."""
    cells = np.stack(
        (grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]), axis=2
    )
    sides = np.roll(cells, -1, axis=2) - cells
    turns = np.cross(np.roll(sides, 1, axis=2), sides)
    normal = turns.sum(axis=2)
    normal /= np.maximum(1e-25, np.linalg.norm(normal, axis=2, keepdims=True))
    length = np.linalg.norm(sides, axis=3)
    corners = (turns * normal[:, :, None]).sum(axis=3) / np.maximum(
        1e-25, length * np.roll(length, 1, axis=2)
    )
    worst = corners.min(axis=2)
    stretch = length.max(axis=2) / np.maximum(length.min(axis=2), 1e-25)
    # A long, thin rectangle can have perfect corner angles.
    shape = worst / np.sqrt(np.maximum(stretch, 1))
    return np.count_nonzero(worst <= 0), -shape.min(), -np.percentile(shape, 5), stretch.max()


def make_layout(mesh, options, target, *, align_bands=True):
    patches, constrained = patch_network(mesh, options, target)
    curves, by_edge = arc_network(patches, constrained)
    xyz = np.array([v.co[:] for v in mesh.vertices])
    lengths = [
        np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xyz[c], axis=0), axis=1))]
        for c in curves
    ]
    boundary_keys = set(by_edge)
    inside = {
        key: flags
        for key, (locked, flags) in constrained.items()
        if locked and key not in boundary_keys
    }
    coarse_target = max(4, (target - 6 * len(inside)) // 4) if inside else target
    patch_curves = [
        set(by_edge[edge_key(a, b)] for a, b in zip(rim, rim[1:] + rim[:1]))
        for _, rim in patches
    ]
    area = sum(f.area for f in mesh.polygons)
    # Even subdivisions per shared arc give each disk an even perimeter.
    # Retain the knots of protected polylines, including bends and end points.
    hard = [constrained.get(edge_key(*c[:2]), (False, ()))[0] for c in curves]

    axis = painted_axis(mesh, xyz) if align_bands and not inside else None
    strips = {}
    tapers = {}
    if axis is not None:
        for i, (group, rim) in enumerate(patches):
            strip = strip_sides(rim, by_edge, xyz, axis)
            if strip is not None:
                strips[i] = strip
            else:
                tip = taper_tip(rim, by_edge, xyz, axis)
                if tip is not None:
                    tapers[i] = tip
    # A generated border can contain hundreds of samples along the same
    # curve after a previous remesh. Preserve junctions and significant bends
    # at the requested resolution. Explicit artist marks retain every knot.
    spacing = sqrt(area / max(1, coarse_target))
    knots = []
    for chain, keep, arc in zip(curves, hard, lengths):
        if not keep:
            knots.append(None)
            continue
        flags = constrained[edge_key(*chain[:2])][1]
        if any(flags) or len(chain) <= 1.5 * (1 + arc[-1] / spacing):
            knots.append(np.arange(len(chain)))
            continue
        path = xyz[chain]
        mandatory = {0, len(chain) - 1}
        spans = [(0, len(chain) - 1)]
        while spans:
            a, b = spans.pop()
            if b - a < 2:
                continue
            chord = path[b] - path[a]
            offsets = path[a + 1 : b] - path[a]
            t = np.clip(offsets @ chord / max(1e-30, chord @ chord), 0, 1)
            errors = np.linalg.norm(offsets - t[:, None] * chord, axis=1)
            peak = int(np.argmax(errors))
            if errors[peak] > 0.07 * spacing:
                k = a + 1 + peak
                mandatory.add(k)
                spans.extend(((a, k), (k, b)))
        knots.append(np.array(sorted(mandatory)))
    minimum = [
        max(2, len(k) // 2 * 2 if k is not None else 0, 8 if c[0] == c[-1] else 0)
        for c, k in zip(curves, knots)
    ]
    arc_lengths = [length[-1] for length in lengths]

    widths = {}
    for i, (_, sides, _) in strips.items():
        area_i = sum(mesh.polygons[f].area for f in patches[i][0])
        run = sum(arc_lengths[j] for side in sides[::2] for j in side) * 0.5
        widths[i] = area_i / max(1e-20, run)

    def budget(spacing):
        counts = []
        for c, length, floor in zip(curves, lengths, minimum):
            n = max(2, 2 * round(length[-1] / (2 * spacing)))
            if c[0] == c[-1]:
                n = max(8, n)
            counts.append(max(n, floor))
        # A sector may be narrow at both endpoints and much wider in between.
        # Size the transverse row count from the mean physical band width.
        for i, (_, sides, _) in strips.items():
            desired = max(2, 2 * round(widths[i] / (2 * spacing)))
            for side in sides[1::2]:
                gap = desired - sum(counts[j] for j in side)
                while gap > 0:
                    j = max(side, key=lambda j: arc_lengths[j] / counts[j])
                    counts[j] += 2
                    gap -= 2
        return evaluate_counts(counts)

    def evaluate_counts(counts):
        counts = strip_counts(counts, minimum, strips, arc_lengths)
        if counts is None:
            return None
        shapes = []
        for i, arcs in enumerate(patch_curves):
            if i in tapers:
                shapes.append((3 * sum(counts[a] for a in arcs) // 2 - 1, 1, 0))
                continue
            if i in strips:
                _, sides, _ = strips[i]
                shapes.append(
                    (
                        sum(counts[a] for a in sides[0]),
                        sum(counts[a] for a in sides[1]),
                        0,
                    )
                )
                continue
            n = sum(counts[i] for i in arcs)
            if n < 4:
                return None
            w, h = grid_shape(n)
            rows = min(3, max(int(min(w, h) >= 2), (min(w, h) - 2) // 3))
            shapes.append((w, h, rows))
        return sum(w * h + 2 * (w + h) * rows for w, h, rows in shapes), counts, shapes

    lo, hi = spacing * 0.04, spacing * 100
    best = None
    tried = set()
    for _ in range(36):
        middle = sqrt(lo * hi)
        plan = budget(middle)
        if plan is None:
            hi = middle
            continue
        if tuple(plan[1]) not in tried:
            tried.add(tuple(plan[1]))
            adjusted = (
                fit_grid_budget(plan, coarse_target, strips.keys() | tapers.keys())
                if not inside
                else plan
            )
            if best is None or abs(adjusted[0] - coarse_target) < abs(
                best[0] - coarse_target
            ):
                best = adjusted
        if plan[0] > coarse_target:
            lo = middle
        else:
            hi = middle
    if best is None:
        if strips:
            return make_layout(mesh, options, target, align_bands=False)
        raise UnsupportedChart("Cannot fit a disk perimeter to this target")
    if not inside and best[0] != coarse_target:
        # A global spacing step can skip the budget when several arcs round
        # up together. Try one extra interval pair on well-sampled arcs.
        original = best[1]
        eligible = sorted(
            (i for i, n in enumerate(original) if n >= 4),
            key=lambda i: -arc_lengths[i] / original[i],
        )
        for delta in (2, -2, 4, -4):
            for curve in eligible:
                counts = original.copy()
                counts[curve] += delta
                if counts[curve] < minimum[curve]:
                    continue
                proposed = evaluate_counts(counts)
                if proposed is None:
                    continue
                candidate = fit_grid_budget(
                    proposed, coarse_target, strips.keys() | tapers.keys()
                )
                if abs(candidate[0] - coarse_target) < abs(best[0] - coarse_target):
                    best = candidate
                    if best[0] == coarse_target:
                        break
            if best[0] == coarse_target:
                break
    if not inside and best[0] > max(1.5 * target, target + 8):
        raise UnsupportedChart(
            f"The protected rows require {best[0]:,} quads at a target of {target:,}"
        )
    _, counts, shapes = best
    points = []
    junctions = {}
    marks = {}
    edge_samples = defaultdict(list)
    curve_ids = []
    for chain, arc, n, required in zip(curves, lengths, counts, knots):
        if arc[-1] <= 1e-14:
            raise UnsupportedChart("Collapsed feature curve")
        if required is not None:
            fixed_arc = arc[required]
            subdiv = np.ones(len(required) - 1, dtype=int)
            for _ in range(n - len(subdiv)):
                subdiv[np.argmax(np.diff(fixed_arc) / subdiv)] += 1
            distances = [
                fixed_arc[i] + (fixed_arc[i + 1] - fixed_arc[i]) * j / k
                for i, k in enumerate(subdiv)
                for j in range(k)
            ]
        else:
            distances = np.arange(n) * arc[-1] / n
        ids = []
        for d in [*distances, arc[-1]]:
            i = min(len(chain) - 2, np.searchsorted(arc, d, side="right") - 1)
            t = (d - arc[i]) / max(1e-30, arc[i + 1] - arc[i])
            a, b = chain[i : i + 2]
            orig = chain[0] if d == 0 else chain[-1] if d == arc[-1] else None
            if orig is not None and orig in junctions:
                vi = junctions[orig]
            else:
                vi = len(points)
                points.append(xyz[a] * (1 - t) + xyz[b] * t)
                if orig is not None:
                    junctions[orig] = vi
            ids.append(vi)
            # Corners are included at t=0 on the outgoing edge of a curve.
            if d < arc[-1]:
                edge_samples[(a, b)].append((vi, t))
            if d > 0:
                if t < 1e-10 and i:
                    edge_samples[(chain[i], chain[i - 1])].append((vi, 0.0))
                else:
                    edge_samples[(b, a)].append((vi, 1 - t))
        curve_ids.append(ids)
        flags = constrained.get(edge_key(*chain[:2]), (False, ()))[1]
        if constrained.get(edge_key(*chain[:2]), (False, ()))[0]:
            for a, b in zip(ids, ids[1:]):
                marks[edge_key(a, b)] = flags
    shared_edges = {
        edge_key(a, b) for chain in curve_ids for a, b in zip(chain, chain[1:])
    }
    boundary_vertices = {v for edge in shared_edges for v in edge}
    midpoints = {}
    mesh.calc_loop_triangles()
    by_face = defaultdict(list)
    for tri in mesh.loop_triangles:
        by_face[tri.polygon_index].append(tri.vertices[:])
    cells = []
    parents = []
    for patch_id, ((group, rim), (w, h, rows)) in enumerate(zip(patches, shapes)):
        strip = strips.get(patch_id)
        if strip or patch_id in tapers:
            k = rim.index(strip[0] if strip else tapers[patch_id][0])
            rim = rim[k:] + rim[:k]
        verts = sorted({v for f in group for v in mesh.polygons[f].vertices})
        index = {v: i for i, v in enumerate(verts)}
        tri = np.asarray([[index[v] for v in t] for f in group for t in by_face[f]])
        coords = xyz[verts]
        if not strip and patch_id not in tapers:
            uv = disk_embedding(coords, tri, [index[v] for v in rim])
            lifted = np.column_stack((uv, np.zeros(len(uv))))
            tree = BVHTree.FromPolygons(lifted, tri, all_triangles=True)
        parameters = {}

        def lift(p):
            q, _, i, _ = tree.find_nearest(p)
            a, b, c = uv[tri[i]]
            d, e = b - a, c - a
            det = d[0] * e[1] - d[1] * e[0]
            if abs(det) < 1e-19:
                raise UnsupportedChart("Collapsed parameter triangle")
            x, y = q.x - a[0], q.y - a[1]
            s = (x * e[1] - y * e[0]) / det
            t = (d[0] * y - d[1] * x) / det
            return np.array([1 - s - t, s, t]) @ coords[tri[i]]

        def vertex(p):
            v = len(points)
            points.append(lift(p))
            parameters[v] = np.asarray(p)[:2]
            return v

        outer = []
        boundary = []
        strip_samples = []
        for a, b in zip(rim, rim[1:] + rim[:1]):
            for vi, t in sorted(edge_samples[(a, b)], key=lambda it: it[1]):
                outer.append(vi)
                if strip:
                    strip_samples.append((index[a], index[b], t))
                if not strip and patch_id not in tapers:
                    boundary.append(lifted[index[a]] * (1 - t) + lifted[index[b]] * t)
        if patch_id in tapers:
            tip = junctions[tapers[patch_id][1]]
            sheet = BVHTree.FromPolygons(coords, tri, all_triangles=True)
            quads = taper_grid(outer, outer.index(tip), points, sheet, axis)
            cells.extend(quads)
            owners = [f for f in group for _ in by_face[f]]
            parents.extend(
                owners[
                    sheet.find_nearest(np.mean([points[i] for i in cell], axis=0))[2]
                ]
                for cell in quads
            )
            continue
        if len(outer) != 2 * (w + h) or len(set(outer)) != len(outer):
            raise UnsupportedChart("Shared patch arcs did not close")
        boundary = np.array(boundary)
        if not strip:
            parameters.update(zip(outer, boundary[:, :2]))
        # Pick evenly spaced core corners. Rotate the grid so its first corner
        # is near a genuine change of direction in the surface silhouette.
        contour = np.array([points[i] for i in outer])
        corners = [0, w, w + h, 2 * w + h]
        side_chords = sum(
            np.linalg.norm(
                np.roll(contour, -end, axis=0) - np.roll(contour, -first, axis=0),
                axis=1,
            )
            for first, end in zip(corners, corners[1:] + [0])
        )
        shift = 0 if strip else -int(np.argmax(side_chords))
        frame = getattr(options, "cap_matrix", None)
        if frame is not None and rows and not inside and not strip:
            projection = cap_plane(contour, frame)
            if projection is not None:
                shift = cap_start(contour, corners, projection)
        outer = list(np.roll(outer, shift))
        boundary = np.roll(boundary, shift, axis=0)
        start = len(cells)
        for row in range(rows):
            radius = 1 - (row + 1) * 1.6 / max(4, min(w, h))
            inner = [vertex(p * radius) for p in boundary]
            cells.extend(
                (a, b, inner[(j + 1) % len(inner)], inner[j])
                for j, (a, b) in enumerate(zip(outer, outer[1:] + outer[:1]))
            )
            outer = inner
        radius = 1 - rows * 1.6 / max(4, min(w, h))
        grid = np.empty((h + 1, w + 1), dtype=int)
        border = (
            [(0, x) for x in range(w)]
            + [(y, w) for y in range(h)]
            + [(h, x) for x in range(w, 0, -1)]
            + [(y, 0) for y in range(h, 0, -1)]
        )
        for key, vi in zip(border, outer):
            grid[key] = vi
        if strip and w > 1 and h > 1:
            positions = np.empty((*grid.shape, 3))
            for key, point in zip(border, contour):
                positions[key] = point
            for y, x, point in polar_grid(contour, w, h, coords, tri, axis, strip[2]):
                positions[y, x] = point
            quality = strip_quality(positions)
            if quality[0] or quality[3] > 8:
                # An overhang or a concave rail can fold a cylindrical projection.
                # Keep all four shared rails and fill their interior on a disk map.
                uv = disk_embedding(coords, tri, [index[v] for v in rim])
                lifted = np.column_stack((uv, np.zeros(len(uv))))
                tree = BVHTree.FromPolygons(lifted, tri, all_triangles=True)
                disk_border = [
                    lifted[a] * (1 - t) + lifted[b] * t for a, b, t in strip_samples
                ]
                core = harmonic_core(disk_border, w, h)
                alternative = positions.copy()
                for y in range(1, h):
                    for x in range(1, w):
                        alternative[y, x] = lift(core[y, x])
                # Blend on the source sheet so the regular rows can turn through
                # an overhang without shortcutting the sculpt in 3D.
                sheet = BVHTree.FromPolygons(coords, tri, all_triangles=True)
                best = positions
                for weight in (0.25, 0.5, 0.75, 1.0):
                    trial = alternative
                    if weight < 1:
                        trial = positions.copy()
                        interior = (1 - weight) * positions[
                            1:-1, 1:-1
                        ] + weight * alternative[1:-1, 1:-1]
                        trial[1:-1, 1:-1] = np.array(
                            [sheet.find_nearest(p)[0] for p in interior.reshape(-1, 3)]
                        ).reshape(interior.shape)
                    score = strip_quality(trial)
                    if score < quality:
                        best, quality = trial, score
                positions = best
            interior = positions[1:-1, 1:-1].reshape(-1, 3)
            grid[1:-1, 1:-1] = np.arange(
                len(points), len(points) + len(interior)
            ).reshape(h - 1, w - 1)
            points.extend(interior)
        elif w > 1 and h > 1:
            core = harmonic_core(boundary * radius, w, h)
            for y in range(1, h):
                for x in range(1, w):
                    grid[y, x] = vertex(core[y, x])
        for y in range(h):
            for x in range(w):
                cells.append(
                    (grid[y, x], grid[y, x + 1], grid[y + 1, x + 1], grid[y + 1, x])
                )
        if inside:
            local_features = {
                key: flags
                for key, flags in inside.items()
                if key[0] in index
                and key[1] in index
                and any(key in mesh.polygons[f].edge_keys for f in group)
            }
            base = cells[start:]
            del cells[start:]
            base = embed_features(
                base, parameters, uv, index, local_features, xyz, points, marks, lift
            )
            for polygon in base:
                center = vertex(
                    np.r_[np.mean([parameters[v] for v in polygon], axis=0), 0.0]
                )
                mids = []
                for a, b in zip(polygon, polygon[1:] + polygon[:1]):
                    key = edge_key(a, b)
                    if key not in midpoints:
                        midpoints[key] = len(points)
                        point = lift(np.r_[(parameters[a] + parameters[b]) * 0.5, 0.0])
                        if (
                            key in marks
                            or a in boundary_vertices
                            and b in boundary_vertices
                            and key in shared_edges
                        ):
                            point = (points[a] + points[b]) * 0.5
                        points.append(point)
                    mids.append(midpoints[key])
                cells.extend(
                    (a, mids[i], center, mids[i - 1]) for i, a in enumerate(polygon)
                )
        states = {
            (mesh.polygons[f].material_index, mesh.polygons[f].use_smooth)
            for f in group
        }
        if len(states) == 1:
            parents.extend([group[0]] * (len(cells) - start))
        else:
            sheet = BVHTree.FromPolygons(coords, tri, all_triangles=True)
            owners = [f for f in group for _ in by_face[f]]
            for cell in cells[start:]:
                center = np.mean([points[v] for v in cell], axis=0)
                parents.append(owners[sheet.find_nearest(center)[2]])
    if inside:
        marks = {
            edge_key(v, midpoints[edge]): flags
            for edge, flags in marks.items()
            if edge in midpoints
            for v in edge
        }
    return points, cells, parents, marks


def rebuild_painted_mesh(mesh, options, target):
    points, cells, parents, marks = make_layout(mesh, options, target)
    # Keep mesh-level layers, material slots and face-domain data on the copy.
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        originals = list(bm.faces)
        original_verts = list(bm.verts)
        source_surface_indices = {v.index for f in originals for v in f.verts}
        used = {i for cell in cells for i in cell}
        verts = {i: bm.verts.new(points[i]) for i in sorted(used)}
        for cell, parent in zip(cells, parents):
            face = bm.faces.new([verts[i] for i in cell])
            face.copy_from(originals[parent])
        crease = bm.edges.layers.float.get("crease_edge")
        guide = bm.edges.layers.bool.get(GUIDE)
        locked = bm.edges.layers.bool.get(
            ".b_remesh_constraint"
        ) or bm.edges.layers.bool.new(".b_remesh_constraint")
        for (a, b), (seam, sharp, weight, marked) in marks.items():
            edge = bm.edges.get((verts[a], verts[b]))
            if edge is None:
                raise UnsupportedChart(
                    "The patch grid could not retain a constrained edge"
                )
            edge[locked] = True
            edge.seam = seam
            edge.smooth = not sharp
            if crease:
                edge[crease] = weight
            if guide:
                edge[guide] = marked
        # Preserve any wire-only geometry attached to the input surface.
        wires = {e for e in bm.edges if e.is_wire}
        keep = {v for e in wires for v in e.verts}
        bmesh.ops.delete(bm, geom=originals, context="FACES_ONLY")
        for e in list(bm.edges):
            if not e.link_faces and e not in wires:
                bm.edges.remove(e)
        for v in original_verts:
            if v.is_valid and v not in keep and not v.link_edges and v.index >= 0:
                # Loose source vertices are independent geometry as well.
                if v.index in source_surface_indices:
                    bm.verts.remove(v)
        bm.normal_update()
        bm.to_mesh(mesh)
        mesh.update()
    finally:
        bm.free()


def painted_sheets(source):
    """Acceleration structures for projecting vertices onto their painted sheet."""
    labels = region_labels(source)
    source.calc_loop_triangles()
    by_label = defaultdict(list)
    for tri in source.loop_triangles:
        i = tri.polygon_index
        by_label[labels[i]].append(tri.vertices[:])
    coords = [v.co for v in source.vertices]
    return {
        k: BVHTree.FromPolygons(coords, triangles, all_triangles=True)
        for k, triangles in by_label.items()
    }


def relax_surface(mesh, source, *, repair_only=False, project_hit=None, pinned_vertices=(), keep_regions=True):
    """Improve the worst corner in each one-ring while staying on its painted sheet."""
    locked = mesh.attributes.get(".b_remesh_constraint")
    pinned = {
        v
        for e in mesh.edges
        if locked and locked.data[e.index].value
        for v in e.vertices
    }
    pinned.update(pinned_vertices)
    cells = np.array([f.vertices[:] for f in mesh.polygons])
    xyz = np.array([v.co[:] for v in mesh.vertices])
    if repair_only:

        def folded(points):
            corners = points[cells]
            edges = np.roll(corners, -1, axis=1) - corners
            turns = np.cross(np.roll(edges, 1, axis=1), edges)
            return (turns * turns.sum(axis=1, keepdims=True)).sum(axis=2).min(
                axis=1
            ) <= 0

        folded_before = folded(xyz)
        if not folded_before.any():
            return
        touching = np.isin(cells, cells[folded_before]).any(axis=1)
        pinned.update(set(range(len(xyz))).difference(cells[touching].ravel()))
    labels = region_labels(mesh) if keep_regions else [0] * len(cells)
    surfaces = None if project_hit else painted_sheets(source)
    fans = [[] for _ in xyz]
    adjacent = [set() for _ in xyz]
    classes = [-1] * len(xyz)
    for i, cell in enumerate(cells):
        for v in cell:
            fans[v].append(i)
            adjacent[v].update(cell)
    border_zone = np.zeros(len(xyz), dtype=bool)
    for v, fan in enumerate(fans):
        if len({labels[f] for f in fan}) > 1 or v in pinned:
            border_zone[list(adjacent[v])] = True
    groups = defaultdict(list)
    for i, fan in enumerate(fans):
        if not fan or i in pinned or len({labels[f] for f in fan}) != 1:
            continue
        used = {classes[v] for v in adjacent[i]}
        color = 0
        while color in used:
            color += 1
        classes[i] = color
        groups[color].append(i)

    def unit(x):
        return x / np.maximum(1e-25, np.linalg.norm(x, axis=-1, keepdims=True))

    def spacing(p):
        lengths = np.linalg.norm(np.roll(p, -1, axis=-2) - p, axis=-1)
        shortest = lengths.min(axis=-1)
        return shortest, shortest / np.maximum(1e-25, lengths.max(axis=-1))

    def quality(p, normal):
        if repair_only:
            normal = unit(
                np.cross(p[..., 2, :] - p[..., 0, :], p[..., 3, :] - p[..., 1, :])
            )
        sides = np.roll(p, -1, axis=-2) - p
        lengths = np.linalg.norm(sides, axis=-1)
        directions = sides / np.maximum(1e-25, lengths[..., None])
        sine = (
            (
                np.cross(np.roll(directions, 1, axis=-2), directions)
                * normal[..., None, :]
            )
            .sum(axis=-1)
            .min(axis=-1)
        )
        aspect = lengths.min(axis=-1) / np.maximum(1e-25, lengths.max(axis=-1))
        return sine if repair_only else sine - 0.32 * (1 - aspect)

    packs = []
    for vs in groups.values():
        vs = np.array(vs)
        n = max(len(fans[v]) for v in vs)
        faces = np.array([fans[v] + [fans[v][-1]] * (n - len(fans[v])) for v in vs])
        ids = cells[faces]
        mask = ids == vs[:, None, None]
        corners = mask.argmax(axis=-1)
        rings = np.arange(len(vs))[:, None], np.arange(n)[None, :]
        trees = [surfaces[labels[fans[v][0]]] for v in vs] if surfaces else []
        packs.append((vs, ids, mask, corners, rings, trees))
    for iteration in range(15):
        change = 0
        for vs, ids, mask, corners, rings, trees in packs:
            p = xyz[ids]
            pos = xyz[vs]
            normal = unit(np.cross(p[:, :, 2] - p[:, :, 0], p[:, :, 3] - p[:, :, 1]))
            original = quality(p, normal)
            worst = original.min(axis=1)
            selected = worst < (0.22 if iteration < 5 else 0.10)
            if not np.any(selected):
                continue
            selected = np.flatnonzero(selected)
            vs = vs[selected]
            p = p[selected]
            pos = pos[selected]
            # Use the sculpt normal as a stable orientation at a pinched row.
            # Its own almost-flat or inverted face gives an ambiguous tangent.
            normal = normal[selected]
            for row in np.flatnonzero(border_zone[vs]):
                centers = p[row].mean(axis=1)
                if project_hit:
                    normal[row] = [project_hit(center, vs[row])[1] for center in centers]
                else:
                    tree = trees[selected[row]]
                    normal[row] = [tree.find_nearest(center)[1] for center in centers]
            original_selected = quality(p, normal)
            corners = corners[selected]
            mask = mask[selected]
            if surfaces:
                trees = [trees[i] for i in selected]
            rings = np.arange(len(vs))[:, None], np.arange(p.shape[1])[None, :]
            a = p[*rings, (corners + 1) % 4]
            b = p[*rings, (corners - 1) % 4]
            size = (
                np.linalg.norm(a - pos[:, None, :], axis=-1)
                + np.linalg.norm(b - pos[:, None, :], axis=-1)
            ).mean(axis=1) * 0.5
            tangent = unit((a[:, 0] - pos))
            cross = unit(np.cross(unit(normal.mean(axis=1)), tangent))
            tangent = unit(np.cross(cross, unit(normal.mean(axis=1))))
            bad = np.argmin(original_selected, axis=1)
            k = np.arange(len(vs))
            candidates = [
                (a + b).mean(axis=1) * 0.5 - pos,
                (a[k, bad] + b[k, bad]) * 0.5 - pos,
            ]
            step = (0.4 if iteration < 5 else 0.15 if iteration < 10 else 0.05) * size[
                :, None
            ]
            for angle in np.arange(8) * np.pi / 4:
                candidates.append(
                    step * (np.cos(angle) * tangent + np.sin(angle) * cross)
                )

            def score(value):
                score = value.min(axis=1) + 0.12 * value.mean(axis=1)
                if repair_only:
                    score -= 2 * (value <= 0).sum(axis=1)
                return score

            best = score(original_selected)
            moved = pos.copy()
            # A nearly rectangular sliver scores well on corner angles.
            # Keep every incident quad inside a spacing envelope, including
            # neighbors of the folded face. Already thin cells may improve.
            shortest, aspect = spacing(p)
            length_floor = np.minimum(shortest, 0.3 * size[:, None])
            aspect_floor = np.minimum(aspect, 0.25)
            for delta in candidates:
                trial = np.array(
                    [
                        project_hit(point, vertex)[0] for vertex, point in zip(vs, pos + delta)
                    ] if project_hit else [
                        tree.find_nearest(point)[0] for tree, point in zip(trees, pos + delta)
                    ]
                )
                candidate = np.where(mask[:, :, :, None], trial[:, None, None, :], p)
                q = quality(candidate, normal)
                accept = score(q) > best + 1e-6
                length, ratio = spacing(candidate)
                accept &= ((length >= length_floor * (1 - 1e-7))
                           & (ratio >= aspect_floor * (1 - 1e-7))).all(axis=1)
                # A concave neighbor can be repaired without introducing another.
                accept &= ~((original_selected > -0.001) & (q < -0.32)).any(axis=1)
                moved[accept] = trial[accept]
                best[accept] = score(q)[accept]
            change += np.count_nonzero(np.linalg.norm(moved - pos, axis=1) > 1e-9)
            xyz[vs] = moved
        if not change:
            break
    if repair_only and folded(xyz).sum() >= folded_before.sum():
        return False
    mesh.vertices.foreach_set("co", np.ascontiguousarray(xyz, dtype=np.float32).ravel())
    mesh.update()
    return True


def space_interior(mesh, source, constraint_name, adaptive):
    """Fit curvature-sized squares on the source with the painted borders fixed."""
    cells = np.asarray([p.vertices[:] for p in mesh.polygons], dtype=np.int32)
    xyz = np.asarray([v.co[:] for v in mesh.vertices])
    labels = np.asarray(region_labels(mesh))
    source_labels = region_labels(source)
    trees = painted_sheets(source)
    coords = [v.co for v in source.vertices]
    surface = (
        BVHTree.FromPolygons(
            coords,
            [tri.vertices[:] for tri in source.loop_triangles],
            all_triangles=True,
        )
        if adaptive > 0
        else None
    )
    pitch = np.empty(len(cells))
    for label in set(labels):
        patch = labels == label
        area = sum(f.area for f, l in zip(source.polygons, source_labels) if l == label)
        base_pitch = sqrt(area / patch.sum())
        patch_cells = cells[patch]
        factors = curvature_spacing(
            surface, xyz[patch_cells].mean(axis=1), 2 * base_pitch, adaptive
        )
        # Average through adjacent quads to avoid an abrupt change of scale.
        corners = patch_cells.ravel()
        visits = np.bincount(corners, minlength=len(xyz)).clip(min=1)
        for _ in range(2):
            at_vertex = (
                np.bincount(corners, weights=np.repeat(factors, 4), minlength=len(xyz))
                / visits
            )
            factors = at_vertex[patch_cells].mean(axis=1)
        pitch[patch] = base_pitch * factors / np.sqrt(np.mean(factors**2))
    pinned = np.zeros(len(xyz), dtype=bool)
    tags = mesh.attributes.get(constraint_name)
    edge_labels = defaultdict(set)
    for face, label in zip(mesh.polygons, labels):
        for l in face.loop_indices:
            edge_labels[mesh.loops[l].edge_index].add(label)
    crease = mesh.attributes.get("crease_edge")
    guide = mesh.attributes.get(GUIDE)
    for edge in mesh.edges:
        if (
            len(edge_labels[edge.index]) != 1
            or edge.use_seam
            or edge.use_edge_sharp
            or (tags and tags.data[edge.index].value)
            or (crease and crease.data[edge.index].value)
            or (guide and guide.data[edge.index].value)
        ):
            pinned[list(edge.vertices)] = True
    ends = np.roll(cells, -1, axis=1)
    a, b = cells.ravel(), ends.ravel()
    degree = np.bincount(a, minlength=len(xyz)) + np.bincount(b, minlength=len(xyz))
    pinned |= degree == 0
    vertex_labels = np.zeros(len(xyz), dtype=int)
    vertex_labels[a] = np.repeat(labels, 4)
    free = np.flatnonzero(~pinned)
    if not len(free):
        return
    size = np.bincount(a, np.repeat(pitch, 4), minlength=len(xyz)) / np.maximum(
        1, np.bincount(a, minlength=len(xyz))
    )
    # The local/global square fit solves across a complete painted surface.
    # The diagonal term limits each step on curved surfaces between projections.
    inertia = 0.16 * degree
    diagonal = degree + inertia

    def accumulate(ids, vec):
        return np.column_stack(
            [np.bincount(ids, col, minlength=len(xyz)) for col in vec.T]
        )

    def apply(x):
        return diagonal[:, None] * x - accumulate(a, x[b]) - accumulate(b, x[a])

    def unit(x):
        return x / np.maximum(1e-25, np.linalg.norm(x, axis=-1, keepdims=True))

    def aspect(points, cell_ids=slice(None)):
        lengths = np.linalg.norm(points[ends[cell_ids]] - points[cells[cell_ids]], axis=2)
        return lengths.max(axis=1) / np.maximum(1e-25, lengths.min(axis=1))

    # Preserve the shape of an existing row when its pinned border prevents
    # the shorter target edge from being attained in both directions.
    aspect_limit = np.maximum(2.5, 1.08 * aspect(xyz)) if adaptive > 0 else None

    # A backtracking step only changes cells incident to the adjusted vertices.
    corner_vertices = cells.ravel()
    incident_faces = np.argsort(corner_vertices, kind="stable") // 4
    offsets = np.r_[0, np.cumsum(np.bincount(corner_vertices, minlength=len(xyz)))]
    all_faces = np.arange(len(cells))

    def incident_to(vertices):
        starts = offsets[vertices]
        counts = offsets[vertices + 1] - starts
        ends = np.cumsum(counts)
        indices = np.repeat(starts - (ends - counts), counts) + np.arange(ends[-1])
        return np.unique(incident_faces[indices])

    for iteration in range(55):
        progress.report(
            0.46 + 0.37 * iteration / 55, f"Fitting quad spacing · {iteration + 1}/55"
        )
        p = xyz[cells]
        dx = (p[:, 1] + p[:, 2] - p[:, 0] - p[:, 3]) * 0.5
        dy = (p[:, 2] + p[:, 3] - p[:, 0] - p[:, 1]) * 0.5
        normal = unit(np.cross(dx, dy))
        u = unit(dx + np.cross(dy, normal)) * pitch[:, None]
        v = np.cross(normal, u)
        steps = np.stack((u, v, -u, -v), axis=1).reshape(-1, 3)
        residual = (
            accumulate(b, steps)
            - accumulate(a, steps)
            + inertia[:, None] * xyz
            - apply(xyz)
        )
        residual[pinned] = 0
        direction = residual / np.maximum(diagonal[:, None], 1)
        prod = (residual * direction).sum(axis=0)
        delta = np.zeros_like(xyz)
        for _ in range(18):
            if np.max(prod) < 1e-15:
                break
            step = apply(direction)
            alpha = prod / np.maximum(1e-30, (direction * step).sum(axis=0))
            delta += alpha * direction
            residual -= alpha * step
            residual[pinned] = 0
            z = residual / np.maximum(diagonal[:, None], 1)
            next_prod = (residual * z).sum(axis=0)
            direction = z + direction * (next_prod / np.maximum(1e-30, prod))
            prod = next_prod
        scale = np.minimum(
            0.8, 0.45 * size / np.maximum(1e-25, np.linalg.norm(delta, axis=1))
        )
        trial = xyz + delta * scale[:, None]
        projected = np.array(
            [trees[vertex_labels[i]].find_nearest(trial[i])[0] for i in free]
        )
        trial[free] = projected

        def minimum_corner(points, cell_ids=slice(None)):
            corners = points[cells[cell_ids]]
            sides = unit(np.roll(corners, -1, axis=1) - corners)
            return (
                (np.cross(np.roll(sides, 1, axis=1), sides) * normal[cell_ids, None, :])
                .sum(axis=2)
                .min(axis=1)
            )

        # A square fit may shortcut around a pole. Backtrack only that
        # neighborhood if the projected step would close a positive corner.
        baseline = minimum_corner(xyz)
        floor = np.minimum(0.08, np.maximum(0.0, baseline) * 0.75)
        cell_ids = slice(None)
        for attempt in range(len(cells) + 6):
            bad = (baseline[cell_ids] > 1e-5) & (
                minimum_corner(trial, cell_ids) < floor[cell_ids]
            )
            if aspect_limit is not None:
                bad |= aspect(trial, cell_ids) > aspect_limit[cell_ids]
            if not bad.any():
                break
            affected = np.unique(cells[all_faces[cell_ids][bad]])
            cell_ids = incident_to(affected)
            if attempt < 6:
                trial[affected] = (xyz[affected] + trial[affected]) * 0.5
            else:
                trial[affected] = xyz[affected]
        else:
            trial[:] = xyz
        change = np.linalg.norm(trial[free] - xyz[free], axis=1)
        xyz[free] = trial[free]
        if np.max(change / np.maximum(1e-20, size[free])) < 0.001:
            break
    mesh.vertices.foreach_set("co", np.ascontiguousarray(xyz, dtype=np.float32).ravel())
    mesh.update()


def join_uv_samples(mesh):
    """Share one UV sample per corner fan bounded by a retained feature."""
    if not mesh.uv_layers:
        return
    locked = mesh.attributes.get(".b_remesh_constraint")
    if locked is None:
        return
    parent = list(range(len(mesh.loops)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for f in mesh.polygons:
        loops = list(f.loop_indices)
        for l, r in zip(loops, loops[1:] + loops[:1]):
            edge = mesh.loops[l].edge_index
            if locked.data[edge].value or mesh.edges[edge].use_seam:
                continue
            if edge not in seen:
                seen[edge] = (l, r)
                continue
            a, b = seen[edge]
            parent[root(a)] = root(r)
            parent[root(b)] = root(l)
    remap = np.array([root(i) for i in range(len(parent))])
    counts = np.bincount(remap, minlength=len(parent)).clip(min=1)
    for layer in mesh.uv_layers:
        coords = np.empty(len(parent) * 2, dtype=np.float32)
        layer.uv.foreach_get("vector", coords)
        mean = np.array(
            [
                np.bincount(remap, w, minlength=len(parent)) / counts
                for w in coords.reshape(-1, 2).T
            ]
        ).T
        layer.uv.foreach_set(
            "vector", np.ascontiguousarray(mean[remap], dtype=np.float32).ravel()
        )


def repair_folded_quads(mesh):
    """Rotate a free interior edge when its two quads admit a convex diagonal."""
    bm = bmesh.new()
    changed = False
    try:
        bm.from_mesh(mesh)
        labels = region_labels(mesh)
        face_set = bm.faces.layers.int.new(".b_remesh_region_work")
        for face in bm.faces:
            face[face_set] = labels[face.index]
        locked = bm.edges.layers.bool.get(".b_remesh_constraint")

        def score(verts, normal):
            sides = [(b.co - a.co) for a, b in zip(verts, verts[1:] + verts[:1])]
            lengths = [edge.length for edge in sides]
            if min(lengths) <= 1e-12:
                return -2.0
            sine = min(
                sides[i - 1].cross(e).dot(normal) / (lengths[i - 1] * lengths[i])
                for i, e in enumerate(sides)
            )
            return sine - 0.15 * (1 - min(lengths) / max(lengths))

        for _ in range(4):
            count = 0
            for face in list(bm.faces):
                if not face.is_valid or score(list(face.verts), face.normal) > 0.03:
                    continue
                best = None
                for loop in face.loops:
                    edge = loop.edge
                    if (
                        not edge.is_manifold
                        or locked
                        and edge[locked]
                        or edge.seam
                        or not edge.smooth
                    ):
                        continue
                    other = loop.link_loop_radial_next
                    neighbor = other.face
                    if (
                        neighbor[face_set] != face[face_set]
                        or neighbor.material_index != face.material_index
                    ):
                        continue
                    if min(len(v.link_edges) for v in edge.verts) <= 3:
                        continue
                    if any(
                        len({f[face_set] for f in v.link_faces}) > 1 for v in edge.verts
                    ):
                        continue
                    # The two perimeter walks start just after the shared edge.
                    left = loop.link_loop_next
                    right = other.link_loop_next
                    ring = [
                        left.vert,
                        left.link_loop_next.vert,
                        left.link_loop_prev.link_loop_prev.vert,
                        right.vert,
                        right.link_loop_next.vert,
                        right.link_loop_prev.link_loop_prev.vert,
                    ]
                    if len(set(ring)) != 6:
                        continue
                    normal = (face.normal + neighbor.normal).normalized()
                    old = min(
                        score(list(face.verts), normal),
                        score(list(neighbor.verts), normal),
                    )
                    for r in (1, 2):
                        cycle = ring[r:] + ring[:r]
                        if bm.edges.get((cycle[0], cycle[3])) is not None:
                            continue
                        polygons = (cycle[:4], cycle[3:] + cycle[:1])
                        quality = min(score(poly, normal) for poly in polygons)
                        if quality > max(0.04, old + 0.05) and (
                            best is None or quality > best[0]
                        ):
                            best = quality, polygons, edge, neighbor
                if best is None:
                    continue
                _, polygons, edge, neighbor = best
                for polygon, parent in zip(polygons, (face, neighbor)):
                    new = bm.faces.new(polygon)
                    new.copy_from(parent)
                    bm.faces.get(polygon).normal_update()
                bm.faces.remove(neighbor)
                bm.faces.remove(face)
                bm.edges.remove(edge)
                count += 1
            if not count:
                break
            changed = True
        if changed:
            bm.faces.layers.int.remove(face_set)
            bm.normal_update()
            bm.to_mesh(mesh)
            mesh.update()
    finally:
        bm.free()

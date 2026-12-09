"""Fit shared rows to ring-shaped paint and the walls adjoining it."""

from collections import defaultdict
from math import pi
import numpy as np
from mathutils.bvhtree import BVHTree

from .bridge import edge_key
from .charts import components, region_labels, UnsupportedChart


def painted_axis(mesh, xyz):
    """Fit a common axis to two nested, nearly circular painted rims."""
    labels = region_labels(mesh)
    uses = defaultdict(list)
    for f in mesh.polygons:
        for key in f.edge_keys:
            uses[key].append(labels[f.index])
    borders = defaultdict(lambda: defaultdict(list))
    for (a, b), owners in uses.items():
        if len(set(owners)) == 1 and len(owners) == 2:
            continue
        for label in set(owners):
            borders[label][a].append(b)
            borders[label][b].append(a)
    best = None
    for neighbors in borders.values():
        if any(len(adj) != 2 for adj in neighbors.values()):
            continue
        loops = list(components(neighbors, neighbors))
        if len(loops) != 2 or min(map(len, loops)) < 8:
            continue
        circles = []
        for loop in loops:
            points = xyz[sorted(loop)]
            origin = points.mean(axis=0)
            local = points - origin
            _, values, axes = np.linalg.svd(local, full_matrices=False)
            if values[2] > 0.18 * values[1] or values[1] < 0.65 * values[0]:
                break
            xy = local @ axes[:2].T
            fit = np.linalg.lstsq(
                np.column_stack((2 * xy, np.ones(len(xy)))),
                (xy * xy).sum(axis=1),
                rcond=None,
            )[0]
            radii = np.linalg.norm(xy - fit[:2], axis=1)
            if radii.std() > 0.15 * radii.mean():
                break
            circles.append((radii.mean(), origin + fit[:2] @ axes[:2], axes))
        if len(circles) != 2:
            continue
        (small, inner, frame), (large, outer, other) = sorted(
            circles, key=lambda c: c[0]
        )
        if (
            abs(frame[2] @ other[2]) < 0.95
            or np.linalg.norm((inner - outer) @ other[:2].T) > 0.18 * large
        ):
            continue
        if best is None or large > best[0]:
            best = (large, outer, other)
    return best


def strip_sides(rim, by_edge, xyz, axis):
    """Identify two opposing circumferential rails in a cylindrical sector."""
    radius, origin, frame = axis
    local = (xyz[rim] - origin) @ frame.T
    angle = np.unwrap(np.arctan2(local[:, 1], local[:, 0]))
    if abs(angle[-1] - angle[0]) > np.pi or not 0.65 < np.ptp(angle) < 1.9 * np.pi:
        return None
    radii = np.linalg.norm(local[:, :2], axis=1)
    if radii.min() < 0.25 * radius or radii.max() > 2.5 * radius:
        return None
    meridian = np.column_stack((radii, local[:, 2]))
    # The principal meridian spans height on a wall and radius on an end band.
    _, _, axes = np.linalg.svd(meridian - meridian.mean(axis=0), full_matrices=False)
    profile = meridian @ axes[0]
    if np.ptp(profile) < 1e-6 * radius:
        return None
    coords = np.column_stack(
        (
            (angle - angle.min()) / np.ptp(angle),
            (profile - profile.min()) / np.ptp(profile),
        )
    )
    arcs = [by_edge[edge_key(a, b)] for a, b in zip(rim, rim[1:] + rim[:1])]
    joints = np.flatnonzero(np.array(arcs) != np.roll(arcs, 1))
    if len(joints) < 4:
        return None
    corners = [
        int(
            joints[
                np.argmin(
                    np.linalg.norm((coords[joints] - corner) * [3.0, 1.0], axis=1)
                )
            ]
        )
        for corner in ((0, 0), (1, 0), (1, 1), (0, 1))
    ]
    if len(set(corners)) != 4:
        return None
    a, b, c, d = corners
    if (b - a) % len(rim) > (d - a) % len(rim):
        a, b, c, d = b, a, d, c
    corners = [a, b, c, d]
    path = np.array([(i - a) % len(rim) for i in corners])
    if np.any(np.diff(path) <= 0):
        return None
    # Reject a cap or an oblique blob whose boundary cannot supply two rails.
    if min(abs(coords[a, 0] - coords[b, 0]), abs(coords[d, 0] - coords[c, 0])) < 0.62:
        return None
    if max(abs(coords[b, 0] - coords[c, 0]), abs(coords[d, 0] - coords[a, 0])) > 0.36:
        return None
    sides = []
    for i, j in zip(corners, corners[1:] + corners[:1]):
        n = (j - i) % len(rim)
        sides.append(tuple(dict.fromkeys(arcs[(i + k) % len(rim)] for k in range(n))))
    return rim[a], sides, axes[0]


def taper_tip(rim, by_edge, xyz, axis):
    """Recognize a narrow crescent bounded by two monotone angular rails."""
    extent, origin, frame = axis
    local = (xyz[rim] - origin) @ frame.T
    angle = np.unwrap(np.arctan2(local[:, 1], local[:, 0]))
    radius = np.linalg.norm(local[:, :2], axis=1)
    span = np.ptp(angle)
    thickness = np.hypot(np.ptp(radius), np.ptp(local[:, 2]))
    if (
        radius.min() < 0.25 * extent
        or radius.max() > 2.5 * extent
        or not 0.65 < span < 1.6 * pi
        or span * radius.mean() < 2.8 * thickness
    ):
        return None
    edges = [by_edge[edge_key(a, b)] for a, b in zip(rim, rim[1:] + rim[:1])]
    if len(set(edges)) > 3:
        return None
    low, high = np.argmin(angle), np.argmax(angle)
    if edges[low] == edges[low - 1] or edges[high] == edges[high - 1]:
        return None
    if abs(np.diff(np.r_[angle, angle[0]])).sum() > 2.25 * span:
        return None
    return rim[low], rim[high]


def taper_quads(ring, tip, points):
    """Tile between convergent rails, with a quad spanning each pointed end."""
    a = ring[: tip + 1]
    b = [ring[0]] + ring[: tip - 1 : -1]
    n, m = len(a) - 1, len(b) - 1
    if len(ring) == 4:
        return [tuple(ring)]
    # States are edges crossing the strip. Each transition consumes two rim
    # edges, except that the first and last quads also consume a common tip.
    states = {(0, 0): (0.0, None, None)}
    xyz = np.asarray([points[v] for v in ring])
    local_id = {v: i for i, v in enumerate(ring)}
    for i in range(n + 1):
        for j in range(m + 1):
            if (i, j) not in states:
                continue
            cost = states[i, j][0]
            for di, dj in ((1, 1), (2, 0), (0, 2), (2, 1), (1, 2)):
                x, y = i + di, j + dj
                if x > n or y > m or (x == n) != (y == m):
                    continue
                if (di + dj == 3) != ((i == 0 and j == 0) or (x == n and y == m)):
                    continue
                cell = list(dict.fromkeys(a[i : x + 1] + b[j : y + 1][::-1]))
                if len(cell) != 4:
                    continue
                corners = xyz[[local_id[v] for v in cell]]
                sides = np.roll(corners, -1, axis=0) - corners
                lengths = np.linalg.norm(sides, axis=1)
                unit = sides / np.maximum(1e-20, lengths[:, None])
                normals = np.cross(np.roll(unit, 1, axis=0), unit)
                ref = normals.sum(axis=0)
                turn = min(normals @ ref) / max(1e-20, np.linalg.norm(ref))
                penalty = (
                    (lengths.max() / max(1e-15, lengths.min())) ** 2
                    + 4 * (1 - turn) ** 2
                    + 1000 * max(0, 0.05 - turn)
                )
                new = cost + penalty
                if (x, y) not in states or new < states[x, y][0]:
                    states[x, y] = (new, (i, j), cell)
    quads = []
    state = (n, m)
    while state != (0, 0):
        if state not in states:
            raise UnsupportedChart("The two taper rails cannot be joined")
        _, state, cell = states[state]
        quads.append(cell)
    return quads


def taper_grid(outer, tip, points, sheet, axis):
    """Inset a narrow loop along the two rails before closing its middle."""
    _, origin, frame = axis
    local = (np.asarray([points[i] for i in outer]) - origin) @ frame.T
    angle = np.unwrap(np.arctan2(local[:, 1], local[:, 0]))
    direction = np.sign(angle[tip] - angle[0])
    along = direction * (angle - angle[0])
    radius = np.linalg.norm(local[:, :2], axis=1)
    rz = np.column_stack((radius, local[:, 2]))
    sides = [np.arange(tip + 1), np.r_[0, np.arange(len(outer) - 1, tip - 1, -1)]]
    span = along[tip]
    inset = min(0.10 * span, span / (len(outer) / 2))
    inner_along = inset + along * (1 - 2 * inset / span)
    rails = []
    for ids in sides:
        order = ids[np.argsort(along[ids], kind="stable")]
        rails.append(
            np.column_stack(
                [np.interp(inner_along, along[order], column[order]) for column in rz.T]
            )
        )
    inner_rz = 0.76 * rails[0] + 0.24 * rails[1]
    inner_rz[tip + 1 :] = (0.24 * rails[0] + 0.76 * rails[1])[tip + 1 :]
    inner_rz[[0, tip]] = (0.5 * rails[0] + 0.5 * rails[1])[[0, tip]]
    theta = angle[0] + direction * inner_along
    polar = np.column_stack(
        (inner_rz[:, 0] * np.cos(theta), inner_rz[:, 0] * np.sin(theta), inner_rz[:, 1])
    )
    inner = []
    for q in origin + polar @ frame:
        inner.append(len(points))
        points.append(np.array(sheet.find_nearest(q)[0]))
    quads = [
        (a, b, inner[(i + 1) % len(inner)], inner[i])
        for i, (a, b) in enumerate(zip(outer, outer[1:] + outer[:1]))
    ]
    quads.extend(taper_quads(inner, tip, points))
    return quads


def strip_counts(counts, lower, strips, lengths):
    """Choose shared integer intervals with equal counts on opposite rails."""
    if not strips:
        return counts
    constraints = []
    for _, sides, _ in strips.values():
        for first, second in zip(sides[:2], sides[2:]):
            row = np.zeros(len(counts))
            row[list(first)] = 1
            row[list(second)] -= 1
            constraints.append(row)
    matrix = np.array(constraints)
    # Prefer changing long arcs, which have room to absorb a shared interval.
    order = np.argsort(-np.asarray(lengths), kind="stable")
    reduced = matrix[:, order].copy()
    pivots = []
    for j in range(len(order)):
        i = len(pivots)
        if i == len(reduced):
            break
        k = i + np.argmax(abs(reduced[i:, j]))
        if abs(reduced[k, j]) < 1e-8:
            continue
        reduced[[i, k]] = reduced[[k, i]]
        reduced[i] /= reduced[i, j]
        factors = reduced[:, j].copy()
        factors[i] = 0
        reduced -= factors[:, None] * reduced[i]
        pivots.append(j)
    preferred = np.asarray(counts, dtype=float)
    system = matrix.copy()
    rhs = np.zeros(len(system))
    for _ in range(len(counts) + 1):
        weighted = system * np.sqrt(preferred)
        fitted = (
            preferred
            - np.sqrt(preferred)
            * np.linalg.lstsq(weighted, system @ preferred - rhs, rcond=1e-9)[0]
        )
        worst = np.argmin(fitted - lower)
        if fitted[worst] >= lower[worst] - 1e-6:
            break
        if any(row[worst] == 1 and np.count_nonzero(row) == 1 for row in system):
            return None
        system = np.vstack((system, np.eye(len(counts))[worst]))
        rhs = np.r_[rhs, lower[worst]]
    units = np.maximum(np.rint(fitted / 2) * 2, lower)[order] / 2
    free = [i for i in range(len(order)) if i not in pivots]

    def complete(values):
        candidate = values.copy()
        candidate[pivots] = -(reduced[: len(pivots), free] @ values[free])
        return candidate

    def violation(candidate):
        floor_error = np.maximum(0, np.asarray(lower)[order] / 2 - candidate)
        parity_error = candidate - np.rint(candidate)
        return floor_error @ floor_error + parity_error @ parity_error

    units = complete(units)
    # Coupled opposite rails can have half-integer pivots after rounding.
    # Correct free intervals before rounding the dependent counts.
    for _ in range(len(counts)):
        loss = violation(units)
        if loss < 1e-10:
            break
        best = None
        for i in free:
            for delta in (-1, 1):
                trial = units.copy()
                trial[i] += delta
                trial = complete(trial)
                score = violation(trial)
                if score >= loss - 1e-10:
                    continue
                key = (
                    score,
                    np.sum((2 * trial - preferred[order]) ** 2 / preferred[order]),
                )
                if best is None or key < best[0]:
                    best = key, trial
        if best is None:
            return None
        units = best[1]
    result = np.empty(len(order), dtype=int)
    result[order] = 2 * np.rint(units).astype(int)
    if np.any(result < lower) or np.any(matrix @ result):
        return None
    return list(result)


def polar_grid(boundary, w, h, coords, triangles, axis, meridian):
    """Interpolate angle and meridian coordinates, then lift onto the source sheet."""
    _, origin, frame = axis

    def parameters(points):
        local = (np.asarray(points) - origin) @ frame.T
        return np.column_stack(
            (
                np.arctan2(local[:, 1], local[:, 0]),
                np.column_stack((np.linalg.norm(local[:, :2], axis=1), local[:, 2]))
                @ meridian,
            )
        )

    uv = parameters(coords)
    boundary_uv = parameters(boundary)
    angles = np.unwrap(boundary_uv[:, 0])
    center = (angles.min() + angles.max()) / 2
    uv[:, 0] = center + (uv[:, 0] - center + pi) % (2 * pi) - pi
    boundary_uv[:, 0] = angles
    tree = BVHTree.FromPolygons(
        np.column_stack((uv, np.zeros(len(uv)))), triangles, all_triangles=True
    )
    ring = np.column_stack((boundary_uv, np.zeros(len(boundary))))
    # Transfinite interpolation uses the corresponding point on both rails;
    # the two transverse edges supply the endpoint corrections on each row.
    lower = np.vstack((ring[:w], ring[w]))
    right = ring[w : w + h + 1]
    upper = ring[w + h : 2 * w + h + 1][::-1]
    left = np.vstack((ring[2 * w + h :], ring[0]))[::-1]
    u = np.arange(1, w) / w
    for y in range(1, h):
        t = y / h
        row = (1 - t) * lower + t * upper
        query = (
            row[1:-1]
            + (1 - u[:, None]) * (left[y] - row[0])
            + u[:, None] * (right[y] - row[-1])
        )
        for x, point in enumerate(query, 1):
            hit, _, f, _ = tree.find_nearest(point)
            ids = triangles[f]
            a, b, c = uv[ids]
            basis = np.stack((b - a, c - a), axis=1)
            weights = np.linalg.lstsq(basis, np.array(hit)[:2] - a, rcond=1e-10)[0]
            yield y, x, coords[ids[0]] + weights @ (coords[ids[1:]] - coords[ids[0]])

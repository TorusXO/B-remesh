"""Trace coherent bends on a triangle proxy, confirming them on the original sculpt."""

import numpy as np

from .detail import unit


def trace_bends(
    xyz, triangles, shared, left, right, normals, tree, to_source, spacing, face_shells
):
    # Work in source units. The normalization transform is a translation and uniform scale.
    transform = np.asarray(to_source)
    points = xyz @ transform[:3, :3].T + transform[:3, 3]
    edge_vectors = points[shared[:, 1]] - points[shared[:, 0]]
    lengths = np.linalg.norm(edge_vectors, axis=1)
    tangents = edge_vectors / np.maximum(lengths[:, None], 1e-30)
    angles = np.arctan2(
        (tangents * np.cross(normals[left], normals[right])).sum(axis=1),
        (normals[left] * normals[right]).sum(axis=1),
    )
    centers = points[triangles].mean(axis=1)
    candidates = np.flatnonzero(np.abs(angles) >= np.deg2rad(3))
    a, b = points[shared[candidates]].transpose(1, 0, 2)
    axis = tangents[candidates]
    faces_l, faces_r = left[candidates], right[candidates]
    direction = np.sign(angles[candidates])

    # Measure both the narrow crease and the integrated bend of a rounded
    # bevel. Sampling at a target-edge scale is less sensitive to tessellation.
    def measure(q_l, q_r):
        hits_l = [tree.find_nearest(point) for point in q_l]
        hits_r = [tree.find_nearest(point) for point in q_r]
        nl = np.asarray([hit[1] for hit in hits_l])
        nr = np.asarray([hit[1] for hit in hits_r])
        valid = ((nl * normals[faces_l]).sum(axis=1) > 0.48) & (
            (nr * normals[faces_r]).sum(axis=1) > 0.48
        )
        if face_shells is not None:
            valid &= (
                face_shells[[hit[2] for hit in hits_l]]
                == face_shells[[hit[2] for hit in hits_r]]
            )
        observed = direction * np.arctan2(
            (axis * np.cross(nl, nr)).sum(axis=1), (nl * nr).sum(axis=1)
        )
        return np.where(valid, observed, 0.0)

    strength = np.zeros(len(shared))
    if not len(candidates):
        return strength.astype(bool)
    inward_l = np.cross(normals[faces_l], axis)
    inward_r = np.cross(axis, normals[faces_r])
    evidence = np.full(len(candidates), np.pi)
    for t in (0.3, 0.7):
        mid = (1 - t) * a + t * b
        narrow = measure(
            0.58 * mid + 0.42 * centers[faces_l], 0.58 * mid + 0.42 * centers[faces_r]
        )
        wide = measure(mid + spacing * inward_l, mid + spacing * inward_r)
        # A long-distance response alone can come from a different nearby
        # detail. Require local support in the same fold direction.
        wide = np.minimum(wide, 3 * np.maximum(0, narrow))
        evidence = np.minimum(evidence, np.maximum(narrow, wide))
    strength[candidates] = np.minimum(evidence, 3 * np.abs(angles[candidates]))

    links = [[] for _ in xyz]
    for i in np.flatnonzero(strength >= np.deg2rad(6)):
        for v in shared[i]:
            links[v].append(i)
    claimed = np.zeros(len(xyz), bool)
    tried = np.zeros(len(shared), bool)
    selected = np.zeros(len(shared), bool)
    paths = 0

    def extend(prev, vertex, end, seed, seen, chain):
        while True:
            incoming = (points[vertex] - points[prev]) / max(
                np.linalg.norm(points[vertex] - points[prev]), 1e-30
            )
            best = None
            for i in links[vertex]:
                if tried[i] or i == seed or angles[i] * angles[seed] <= 0:
                    continue
                x, y = shared[i]
                other = y if x == vertex else x
                if claimed[other] or (
                    other in seen and (other != end or len(chain) < 3)
                ):
                    continue
                straight = float(incoming @ (points[other] - points[vertex])) / max(
                    lengths[i], 1e-30
                )
                if straight < 0.55:
                    continue
                score = straight**2 * (
                    0.7 + 0.3 * min(1.0, strength[i] / strength[seed])
                )
                if best is None or score > best[0]:
                    best = (score, i, other)
            if best is None:
                return vertex
            _, i, other = best
            chain.append(i)
            tried[i] = True
            if other == end:
                return end
            seen.add(other)
            prev, vertex = vertex, other

    for seed in np.argsort(-strength, kind="stable"):
        if strength[seed] < np.deg2rad(24):
            break
        a, b = shared[seed]
        if tried[seed] or claimed[a] or claimed[b]:
            continue
        chain = [seed]
        seen = {a, b}

        tried[seed] = True
        end = extend(a, b, a, seed, seen, chain)
        if end != a:
            extend(b, a, end, seed, seen, chain)
        if len(chain) >= 3 and lengths[chain].sum() >= 5 * spacing:
            selected[chain] = True
            claimed[list(seen)] = True
            paths += 1
    print(
        f"B-remesh traced {paths:,} source-confirmed outlines along {selected.sum():,} proxy edges",
        flush=True,
    )
    return selected


def panel_field(xyz, cells, ids, rails, *, barriers=None, iterations=8):
    """Carry the outline cross across neighboring tangent planes, stopping at ridges."""
    p = xyz[cells]
    n = unit(np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]))
    u = unit(p[:, 1] - p[:, 0] - n * ((p[:, 1] - p[:, 0]) * n).sum(axis=1)[:, None])
    v = np.cross(n, u)
    delta = np.roll(p, -1, axis=1) - p
    phase = np.arctan2(
        (delta * v[:, None]).sum(axis=2), (delta * u[:, None]).sum(axis=2)
    )
    cross = np.exp(4j * phase)
    field = (cross * rails[ids]).sum(axis=1)
    field /= np.maximum(1.0, np.abs(field))
    order = np.argsort(ids.ravel(), kind="stable")
    pair = ids.ravel()[order[1:]] == ids.ravel()[order[:-1]]
    left, right = order[:-1][pair], order[1:][pair]
    links = np.arange(cells.size)
    links[left], links[right] = right, left
    links = links.reshape(cells.shape)
    face = links // 4
    barriers = rails if barriers is None else barriers
    smooth = ((n[:, None] * n[face]).sum(axis=2) > 0.88) & ~(rails | barriers)[ids]
    smooth &= face != np.arange(len(cells))[:, None]
    rotation = cross * np.conj(cross.ravel()[links])
    field = fill_panel_field(field, face, smooth, rotation, iterations)
    angle = np.angle(field) / 4
    axis = u * np.cos(angle[:, None]) + v * np.sin(angle[:, None])
    return axis, np.abs(field), links, smooth


def fill_panel_field(anchors, neighbor, smooth, rotation, iterations=8):
    """Transport rail directions over each connected panel in quarter turns."""
    field = anchors.copy()
    seeded = np.abs(anchors) > 0.05
    reached = seeded.copy()
    front = np.flatnonzero(seeded)
    while len(front):
        new = np.unique(neighbor[front][smooth[front]])
        new = new[~reached[new]]
        if not len(new):
            break
        adj = neighbor[new]
        incoming = smooth[new] & reached[adj]
        values = (rotation[new] * field[adj] * incoming).sum(axis=1)
        field[new] = values / np.maximum(1, incoming.sum(axis=1))
        reached[new] = True
        front = new
    # Blend competing fronts while retaining the rail directions. Magnitude
    # measures their agreement. Unsupported islands keep zero influence.
    free = np.flatnonzero(reached & ~seeded)
    adj = neighbor[free]
    weights = rotation[free] * smooth[free]
    sums = 1 + smooth[free].sum(axis=1)
    for _ in range(iterations):
        field[free] = (field[free] + (weights * field[adj]).sum(axis=1)) / sums
    return field


def fit_panel_rows(xyz, cells, rails, outlines, tracker, seeds, spacing):
    """Fit shared edges to the contour field with a pinned graph Laplacian."""
    from .planner import edge_keys, edge_table

    edges, ids = edge_table(cells)
    keys = edge_keys(*edges.T)
    contour = np.isin(keys, edge_keys(*outlines.T))
    fixed_edges = np.isin(keys, edge_keys(*rails.T)) | (np.bincount(ids.ravel()) != 2)
    for _ in range(2):
        xyz, seeds = _fit_rows(
            xyz, cells, edges, ids, contour, fixed_edges, tracker, seeds, spacing
        )
    return xyz, seeds


def _fit_rows(xyz, cells, edges, ids, contour, fixed_edges, tracker, seeds, spacing):
    from .planner import bounded_move

    axis, confidence, links, smooth = panel_field(
        xyz, cells, ids, contour, barriers=fixed_edges, iterations=32
    )
    q = xyz[cells]
    area_vector = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
    normal = unit(area_vector)
    across = np.cross(normal, axis)
    delta = np.roll(q, -1, axis=1) - q
    length = np.linalg.norm(delta, axis=2)
    directions = unit(delta)
    # Match both opposite edge pairs to one consistent frame per quad.
    u = directions[:, 0] - directions[:, 2]
    v = directions[:, 1] - directions[:, 3]
    c = (u * axis + v * across).sum(axis=1)
    s = (u * across - v * axis).sum(axis=1)
    swap = np.abs(s) > np.abs(c)
    along = (
        np.where(swap[:, None], across, axis) * np.sign(np.where(swap, s, c))[:, None]
    )
    side = np.cross(normal, along)
    desired = np.stack((along, side, -along, -side), axis=1)
    # Fade where rail directions conflict, near a degenerate corner, or
    # where the existing grid would need a different 90-degree assignment.
    weight = confidence * np.clip((np.maximum(np.abs(c), np.abs(s)) - 1.8) / 1.5, 0, 1)
    # Average area only across smooth shared edges. This retains broad
    # density changes and gives adjacent faces compatible local edge lengths.
    neighbors = links // 4
    area = 0.5 * np.linalg.norm(area_vector, axis=1)
    for _ in range(8):
        area += 0.2 * ((area[neighbors] - area[:, None]) * smooth).sum(axis=1)
    pitch = np.sqrt(area)[:, None]
    wanted_length = 0.25 * length + 0.75 * np.clip(pitch, 0.5 * length, 2 * length)
    residual = (desired * wanted_length[:, :, None] - delta) * weight[:, None, None]
    rhs = np.column_stack(
        [
            np.bincount(cells.ravel(), col.ravel(), minlength=len(xyz))
            for col in (np.roll(residual, 1, axis=1) - residual).transpose(2, 0, 1)
        ]
    )
    a, b = edges.T
    pinned = np.zeros(len(xyz), bool)
    pinned[edges[fixed_edges]] = True
    pinned[cells[contour[ids].any(axis=1) | (confidence < 0.15)]] = True
    rhs[pinned] = 0
    # Each interior edge occurs in two faces. A small positional penalty
    # bounds low-frequency drift on large panels and keeps open ends stable.
    degree = np.bincount(edges.ravel(), minlength=len(xyz))
    diagonal = 2 * degree + 0.08
    shift = np.zeros_like(rhs)
    for _ in range(24):
        neighbor = np.column_stack(
            [
                np.bincount(a, col[b], minlength=len(xyz))
                + np.bincount(b, col[a], minlength=len(xyz))
                for col in shift.T
            ]
        )
        shift = (rhs + 2 * neighbor) / diagonal[:, None]
        shift[pinned] = 0
    shortest = np.full(len(xyz), np.inf)
    np.minimum.at(
        shortest, cells.ravel(), np.minimum(length, np.roll(length, 1, axis=1)).ravel()
    )
    limit = np.minimum(0.9 * shortest, 1.25 * spacing)
    shift *= np.minimum(1, limit / np.maximum(np.linalg.norm(shift, axis=1), 1e-20))[
        :, None
    ]
    # Keep the contour fit as a positional target. At ordinary four-way
    # vertices encourage both topological continuations to turn gradually.
    # Across a pole there is no unique continuation.
    field_target = xyz + shift
    fixed = pinned.copy()
    fixed[cells[~smooth]] = True
    fixed[np.roll(cells, -1, axis=1)[~smooth]] = True
    shift += _fair_panel_rows(field_target, cells, links, degree, fixed, limit)
    active = np.flatnonzero(np.linalg.norm(shift, axis=1) > 1e-5 * spacing)
    if not len(active):
        return xyz, seeds
    fitted, parents = tracker.walk(xyz[active] + shift[active], seeds[active])
    trial = xyz.copy()
    trial[active] = fitted
    affected = cells[np.isin(cells, active).any(axis=1)]
    moved = bounded_move(xyz, trial, affected, preserve_shape=True)
    closest, new_seeds = tracker.walk(moved[active], parents)
    if np.any(np.linalg.norm(closest - moved[active], axis=1) > 0.75 * spacing):
        return xyz, seeds
    seeds[active] = new_seeds
    return moved, seeds


def _fair_panel_rows(xyz, cells, links, degree, fixed, limit):
    """Fit consecutive row segments in the surface tangent plane."""
    centers = np.flatnonzero((degree == 4) & ~fixed)
    if not len(centers):
        return np.zeros_like(xyz)
    # Around each regular vertex, crossing either side edge reaches the
    # opposite neighbor of the other side. Match by connectivity even when
    # two visible edges are nearly parallel on a pinched quad.
    first = np.zeros(len(xyz), dtype=np.intp)
    first[cells.ravel()] = np.arange(cells.size)
    f, k = np.divmod(first[centers], 4)
    g, j = np.divmod(links[f, k], 4)
    h, i = np.divmod(links[f, (k - 1) % 4], 4)
    left = np.r_[cells[f, (k - 1) % 4], cells[f, (k + 1) % 4]]
    right = np.r_[cells[g, (j + 2) % 4], cells[h, (i - 1) % 4]]
    center = np.tile(centers, 2)
    # Skip inconsistent winding or non-manifold fans.
    ok = (cells[g, (j + 1) % 4] == centers) & (cells[h, i] == centers)
    ok = np.tile(ok, 2) & (left != right)
    center, left, right = center[ok], left[ok], right[ok]
    q = xyz[cells]
    face_normal = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
    normals = np.zeros_like(xyz)
    for corner in cells.T:
        np.add.at(normals, corner, face_normal)
    normal = unit(normals[center])
    lengths = np.linalg.norm(xyz[left] - xyz[center], axis=1)
    total = lengths + np.linalg.norm(xyz[right] - xyz[center], axis=1)
    # Permit gradual changes of pitch through a row. An abrupt jump gets
    # pulled toward the neighboring spacing instead of locking in a pinch.
    right_weight = np.clip(lengths / np.maximum(total, 1e-30), 0.43, 0.57)
    left_weight = 1.0 - right_weight

    def scatter(index, weights):
        return np.bincount(index, weights, minlength=len(xyz))

    tether = 0.16
    mass = tether + scatter(center, None)
    mass += scatter(left, left_weight**2) + scatter(right, right_weight**2)
    points = xyz.copy()
    for _ in range(12):
        residual = points[center] - (
            left_weight[:, None] * points[left] + right_weight[:, None] * points[right]
        )
        residual -= normal * (residual * normal).sum(axis=1)[:, None]
        force = np.column_stack([
            scatter(center, col) - scatter(left, left_weight * col) - scatter(right, right_weight * col)
            for col in residual.T
        ])
        offset = points - xyz
        offset -= 0.48 * (force + tether * offset) / mass[:, None]
        size = np.linalg.norm(offset, axis=1)
        offset *= np.minimum(1, limit / np.maximum(size, 1e-30))[:, None]
        offset[fixed] = 0
        points = xyz + offset
    return points - xyz


def opposing_rows(xyz, cells, ids, outlines, protected, target):
    """March from oriented outline sides to opposite edges of connected quads."""
    p = xyz[cells]
    normal = unit(np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]))
    side = np.roll(p, -1, axis=1) - p
    lengths = np.linalg.norm(side, axis=2)
    area = np.linalg.norm(np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]), axis=1) / 2
    spacing = np.sqrt(area.sum() / target)
    uses = np.bincount(ids.ravel(), minlength=len(outlines))
    order = np.argsort(ids.ravel(), kind="stable")
    starts = np.r_[0, np.cumsum(uses)]
    shared = starts[:-1][uses == 2]
    a, b = order[shared], order[shared + 1]
    across = np.full(cells.size, -1, np.int32)
    across[a], across[b] = b, a
    front = np.flatnonzero(outlines[ids.ravel()])
    tangent = unit(side.reshape(-1, 3)[front])
    distance = np.zeros(len(front))
    visited = np.zeros(len(cells), bool)
    proposals = np.zeros_like(xyz)
    votes = np.zeros(len(xyz), np.int32)
    for _ in range(8):
        if not len(front):
            break
        face, k = np.divmod(front, 4)
        # Fronts meeting from different contours (or opposite sides of a
        # closed contour) stop here. Never continue onto a neighboring sheet.
        unique = np.bincount(face, minlength=len(cells))[face] == 1
        opposite = (k + 2) % 4
        far = ids[face, opposite]
        axis = unit(
            tangent - normal[face] * (tangent * normal[face]).sum(axis=1)[:, None]
        )
        near_a, near_b = p[face, k], p[face, (k + 1) % 4]
        far_a, far_b = p[face, (k + 3) % 4], p[face, opposite]
        inward = np.cross(normal[face], axis)
        step = (far_a + far_b - near_a - near_b) * 0.5
        width = (step * inward).sum(axis=1)
        distance += np.linalg.norm(step, axis=1)
        ok = (
            unique
            & ~visited[face]
            & ~protected[far]
            & (uses[far] == 2)
            & (width > 0.1 * lengths[face, k])
            & (distance <= 8 * spacing)
            & ((unit(far_b - far_a) * axis).sum(axis=1) > 0.55)
        )
        visited[face] = True
        # Preserve the width of the panel and its local along-rail spacing.
        # Center the next rail over the previous one, with the orientation
        # transported from the starting contour. Adjacent segments share votes.
        center = (near_a + near_b) * 0.5 + inward * width[:, None]
        half = axis * (0.5 * lengths[face, opposite])[:, None]
        limit = 0.30 * lengths[face].min(axis=1)
        for col, delta in (
            ((k + 3) % 4, center - half - far_a),
            (opposite, center + half - far_b),
        ):
            delta *= np.minimum(
                1, limit / np.maximum(np.linalg.norm(delta, axis=1), 1e-30)
            )[:, None]
            vertex = cells[face[ok], col[ok]]
            np.add.at(proposals, vertex, delta[ok])
            np.add.at(votes, vertex, 1)
        next_side = across[4 * face + opposite]
        ok &= (normal[face] * normal[np.maximum(next_side, 0) // 4]).sum(axis=1) > 0.90
        front, tangent, distance = next_side[ok], axis[ok], distance[ok]
    # Use only joined segments. Isolated traces at poles and incomplete
    # sections do not define an outer rail. Keep feature and border points.
    hard_sides = (protected | (uses != 2))[ids]
    votes[cells[hard_sides]] = 0
    votes[np.roll(cells, -1, axis=1)[hard_sides]] = 0
    active = votes >= 2
    result = xyz.copy()
    result[active] += proposals[active] / votes[active, None]
    return result, active


def align_panels(xyz, cells, edges, ids, rails, protected, tracker, seeds):
    """Fit the cage's local edge directions before budgeting subdivisions."""
    from .planner import bounded_move, edge_keys, edge_table
    from .poles import corner_sectors, fit_stars

    features = edge_keys(*edges[rails].T)
    fixed = edge_keys(*edges[protected].T)

    def quality(q, normal, tangent, perp):
        e = np.roll(xyz[q], -1, axis=1) - xyz[q]
        d = unit(e)
        sign = (
            (np.cross(np.roll(d, 1, axis=1), d) * normal[:, None])
            .sum(axis=2)
            .min(axis=1)
        )
        length = np.linalg.norm(e, axis=2)
        shape = np.minimum(
            sign, length.min(axis=1) / np.maximum(length.max(axis=1), 1e-20)
        )
        cosine = np.maximum(
            np.abs((d * tangent[:, None]).sum(axis=2)),
            np.abs((d * perp[:, None]).sum(axis=2)),
        )
        return shape, cosine.mean(axis=1)

    def cost(first, second, normal, tangent, perp):
        s0, a0 = quality(first, normal, tangent, perp)
        s1, a1 = quality(second, normal, tangent, perp)
        shape = np.minimum(s0, s1)
        score = 3 * (a0 + a1) * 0.5 + 0.36 * shape - 20 * np.maximum(0, 0.12 - shape)
        return score, shape

    for _ in range(6):
        excess, corner_weight, landing = corner_sectors(xyz, cells, edges, ids, rails, protected)
        axis, weight, _, _ = panel_field(xyz, cells, ids, rails, barriers=protected)
        corners = xyz[cells]
        n = unit(np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1]))
        # Change the shared diagonal of two quads when a different connection
        # follows the transported cross and keeps both corner fans well shaped.
        counts = np.bincount(ids.ravel(), minlength=len(edges))
        order = np.argsort(ids.ravel(), kind="stable")
        offsets = np.r_[0, np.cumsum(counts)]
        valid = (counts == 2) & ~protected
        selected = np.flatnonzero(valid)
        a, b = order[offsets[selected]], order[offsets[selected] + 1]
        f, g = a // 4, b // 4
        ok = (
            (weight[f] > 0.15) & (weight[g] > 0.15) & ((n[f] * n[g]).sum(axis=1) > 0.96)
        )
        a, b, f, g = a[ok], b[ok], f[ok], g[ok]
        if not len(f):
            break
        shift = np.arange(4)
        va = cells[f[:, None], (a[:, None] + shift) % 4]
        vb = cells[g[:, None], (b[:, None] + shift) % 4]
        hexagon = np.column_stack(
            (va[:, 1], va[:, 2], va[:, 3], va[:, 0], vb[:, 2], vb[:, 3])
        )
        deg = np.bincount(edges.ravel(), minlength=len(xyz))
        # Reserve irregular junctions for transitions. On smooth panels of
        # similar pitch, favor four-way vertices so both rows can continue.
        area = np.linalg.norm(
            np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1]), axis=1
        )
        smallest = np.full(len(xyz), np.inf)
        largest = np.zeros(len(xyz))
        normal_sum = np.zeros_like(xyz)
        for col in cells.T:
            np.minimum.at(smallest, col, area)
            np.maximum.at(largest, col, area)
            np.add.at(normal_sum, col, n)
        coherence = np.linalg.norm(normal_sum, axis=1) / np.maximum(deg, 1)
        similar_pitch = np.sqrt(smallest / np.maximum(largest, 1e-30)).clip(0, 1)
        pole_cost = 0.09 + 0.55 * similar_pitch * np.clip((coherence - 0.92) / 0.08, 0, 1)
        pole_cost[edges[protected | (counts != 2)]] = 0.10
        # Reserve low-curvature sites just inside each turning guide for poles.
        # An edit can move a 3/5 pair there without changing the guide edges.
        pole_cost *= 1 - 0.55 * landing * coherence.clip(0, 1)**8
        mean_normal = unit(n[f] + n[g])
        tangent = axis[f]
        perp = unit(np.cross(mean_normal, tangent))
        edge_axis = unit(xyz[edges[:, 1]] - xyz[edges[:, 0]])
        star = np.zeros_like(xyz)
        np.add.at(star, edges[:, 0], edge_axis)
        np.add.at(star, edges[:, 1], -edge_axis)

        def continuation(k):
            # When a diagonal meets three other edges, the two hexagon
            # sides form one row. The remaining outside edge continues
            # the diagonal. Score both actual continuations in the plane.
            score = np.zeros(len(f))

            def planar(direction):
                component = (direction * mean_normal).sum(axis=1)
                return unit(direction - mean_normal * component[:, None])

            for j in (k, k + 3):
                vertex = hexagon[:, j]
                before = unit(xyz[hexagon[:, (j - 1) % 6]] - xyz[vertex])
                after = unit(xyz[hexagon[:, (j + 1) % 6]] - xyz[vertex])
                diagonal = unit(xyz[hexagon[:, (j + 3) % 6]] - xyz[vertex])
                outside = star[vertex] - before - after
                if k == 0:
                    outside -= diagonal
                bend = 2 + (planar(before) * planar(after)).sum(axis=1)
                bend += (planar(diagonal) * planar(outside)).sum(axis=1)
                score += np.where(deg[vertex] == (4 if k == 0 else 3), 0.18 - bend, 0)
            return score

        best, _ = cost(va, vb, mean_normal, tangent, perp)
        best += continuation(0)
        old = best.copy()
        new_a, new_b = va.copy(), vb.copy()
        for k in (1, 2):
            q0 = hexagon[:, (shift + k) % 6]
            q1 = hexagon[:, (shift + k + 3) % 6]
            value, shape = cost(q0, q1, mean_normal, tangent, perp)
            value += continuation(k)
            new0, new1 = q0[:, 0], q1[:, 0]
            key = edge_keys(new0, new1)
            available = ~np.isin(key, edge_keys(*edges.T))
            # Eject poles from the collar when possible. Keep all manifold
            # vertex fans and avoid accumulating high-valence junctions.
            avail = (
                available
                & (shape > 0)
                & (deg[va[:, 0]] > 3)
                & (deg[va[:, 1]] > 3)
                & (deg[new0] < 6)
                & (deg[new1] < 6)
            )
            for vertex in (new0, new1):
                value -= pole_cost[vertex] * (2 * (deg[vertex] - 4) + 1)
            for vertex in (va[:, 0], va[:, 1]):
                value -= pole_cost[vertex] * (1 - 2 * (deg[vertex] - 4))
            # One sector loses a spoke at either end of the old diagonal.
            # Each end of the new diagonal gains one. Score the four actual
            # face fans, including junctions where three or more guides meet.
            for offset in (0, 1):
                corner = 4*f + (a+offset)%4
                value += 0.65*corner_weight[corner]*(2*excess[corner]-1)
            for face, loop in ((f,a),(g,b)):
                corner = 4*face + (loop+k+1)%4
                value -= 0.65*corner_weight[corner]*(2*excess[corner]+1)
            routed = np.maximum(landing[new0], landing[new1]) > 0
            avail &= ~routed | ((deg[new0] < 5) & (deg[new1] < 5))
            win = avail & (value > best)
            new_a[win], new_b[win], best[win] = q0[win], q1[win], value[win]
        gain = best - old
        # Reject repeated vertices in the union and edits sharing any vertex.
        gain[(np.diff(np.sort(hexagon, axis=1), axis=1) == 0).any(axis=1)] = 0
        choices = np.flatnonzero(gain > 0.015)
        priority = np.zeros(len(xyz))
        np.maximum.at(priority, hexagon[choices].ravel(), np.repeat(gain[choices], 6))
        choices = choices[
            (priority[hexagon[choices]] <= gain[choices, None]).all(axis=1)
        ]
        # Break exact score ties deterministically, including symmetric inputs.
        used = np.zeros(len(xyz), bool)
        applied = 0
        for j in choices:
            ring = hexagon[j]
            if not used[ring].any():
                cells[f[j]], cells[g[j]] = new_a[j], new_b[j]
                used[ring] = True
                applied += 1
        if not applied:
            break
        edges, ids = edge_table(cells)
        keys = edge_keys(*edges.T)
        rails, protected = np.isin(keys, features), np.isin(keys, fixed)
    axis, weight, _, _ = panel_field(xyz, cells, ids, rails, barriers=protected)
    pinned = np.zeros(len(xyz), bool)
    pinned[edges[protected | (np.bincount(ids.ravel()) != 2)]] = True
    for _ in range(7):
        p = xyz[cells]
        normal = unit(np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]))
        tangent = unit(axis - normal * (axis * normal).sum(axis=1)[:, None])
        side = np.cross(normal, tangent)
        mid = p.mean(axis=1, keepdims=True)
        delta = np.roll(p, -1, axis=1) - p
        along = unit(delta[:, 0] - delta[:, 2])
        angle = np.arctan2((along * side).sum(axis=1), (along * tangent).sum(axis=1))
        correction = -(np.mod(angle + np.pi / 4, np.pi / 2) - np.pi / 4) * weight
        local = p - mid
        # Rotate each face toward its cross about its own center; accumulate
        # compatible displacements on the connected surface before projection.
        wanted = (
            mid
            + local * np.cos(correction[:, None, None])
            + np.cross(normal[:, None], local) * np.sin(correction[:, None, None])
        )
        desired = np.column_stack(
            [
                np.bincount(cells.ravel(), wanted[:, :, i].ravel(), len(xyz))
                for i in range(3)
            ]
        )
        desired /= np.maximum(1, np.bincount(cells.ravel(), minlength=len(xyz)))[
            :, None
        ]
        fit, tri = tracker.walk(0.3 * xyz + 0.7 * desired, seeds)
        fit[pinned] = xyz[pinned]
        xyz = bounded_move(xyz, fit, cells)
        _, seeds = tracker.walk(xyz, tri)
    xyz, seeds = fit_stars(xyz, cells, edges, ids, rails, protected, tracker, seeds)
    return xyz, cells, edges, ids, rails, protected, seeds

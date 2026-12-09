"""Place quad stars at competing contour directions and route rows around rail corners."""

import numpy as np

from .detail import unit


def turning_guides(lines):
    """Find actual turning or branching input curves before tracing cage edges."""
    arms = {}
    for a, b, weight in lines:
        direction = np.asarray(b) - np.asarray(a)
        length = np.linalg.norm(direction)
        if weight <= 0 or length <= 1e-12:
            continue
        for point, arm in ((a, direction / length), (b, -direction / length)):
            junction = arms.setdefault(tuple(point), [])
            if len(junction) >= 2 or (
                junction and junction[0] @ arm > -np.cos(np.deg2rad(35))
            ):
                return True
            junction.append(arm)
    return False


def corner_grid(uv, rim, flags, face_count):
    """Plan a pole fan or a strip-count transition between distinct guide arms."""
    p = uv[rim]
    span = min(2, (len(rim) - 1) // 10 + 1)
    incoming = unit(p - np.roll(p, span, axis=0))
    outgoing = unit(np.roll(p, -span, axis=0) - p)
    det = incoming[:, 0] * outgoing[:, 1] - incoming[:, 1] * outgoing[:, 0]
    turn = np.arctan2(det, (incoming * outgoing).sum(axis=1))
    # Each side needs to contain an interval on either side of its seam.
    corners = []
    for i in np.argsort(-turn, kind="stable"):
        if turn[i] < np.deg2rad(33):
            break
        if all(min((i - j) % len(p), (j - i) % len(p)) > span for j in corners):
            corners.append(i)
    side = unit(np.roll(p, -1, axis=0) - p)
    prev = np.roll(side, 1, axis=0)
    immediate = np.arctan2(
        prev[:, 0] * side[:, 1] - prev[:, 1] * side[:, 0], (prev * side).sum(axis=1)
    )
    crisp = np.flatnonzero(immediate > np.deg2rad(33))
    if len(crisp) == 4 and immediate.min() > -np.deg2rad(12):
        corners = crisp
    n = len(corners)
    if n not in (3, 4, 5) or turn.min() < -np.deg2rad(30):
        return
    corners = np.sort(corners)
    on_guide = flags | np.roll(flags, 1)
    if on_guide[corners].sum() < 2:
        return
    sizes = (np.roll(corners, -1) - corners) % len(p)
    if n == 4:
        # A reduction needs four sustained rails or continuations. Rounded
        # lobes and stair-stepped trim can also have four local turning peaks.
        supported = []
        for start, size in zip(corners, sizes):
            arc = p[(start + np.arange(size + 1)) % len(p)]
            steps = np.linalg.norm(np.diff(arc, axis=0), axis=1)
            length = steps.sum()
            if np.linalg.norm(arc[-1] - arc[0]) < 0.975 * length:
                return
            traced = flags[(start + np.arange(size)) % len(p)]
            supported.append(steps[traced].sum() > 0.5 * length)
        if not ((supported[0] and supported[2]) or (supported[1] and supported[3])):
            return
        return taper_grid(uv, rim, corners, sizes, face_count)
    # The two halves of side i are opposite seams i-1 and i+1.
    system = np.roll(np.eye(n), 1, axis=1) + np.roll(np.eye(n), -1, axis=1)
    counts = np.rint(np.linalg.solve(system, sizes)).astype(int)
    if counts.min() < 1 or not np.array_equal(system @ counts, sizes):
        return
    total = counts @ np.roll(counts, 1)
    if total < 3 or not 0.48 <= 2 * total / face_count <= 1.6:
        return
    split = (corners + np.roll(counts, 1)) % len(rim)
    pole = p[split].mean(axis=0)
    positions, influence = [pole], [1.0]
    seams = []
    for midpoint, count in zip(split, counts):
        t = np.arange(1, count, dtype=float) / count
        start = len(uv) + len(positions)
        positions.extend((1 - t[:, None]) * p[midpoint] + t[:, None] * pole)
        influence.extend(t)
        seams.append(np.r_[rim[midpoint], np.arange(start, start + len(t)), len(uv)])
    faces = []
    for i, corner in enumerate(corners):
        width, height = counts[i - 1], counts[i]
        idx = np.empty((height + 1, width + 1), dtype=np.int32)
        idx[0] = rim[(corner + np.arange(width + 1)) % len(rim)]
        idx[:, 0] = rim[(corner - np.arange(height + 1)) % len(rim)]
        idx[:, -1], idx[-1] = seams[i], seams[i - 1]
        s = np.arange(1, width)[None, :, None] / width
        t = np.arange(1, height)[:, None, None] / height
        # Opposite sides are straight seams. Blend the sampled guide sides
        # exactly and retain the pole coefficient for the location search.
        st = s * t
        grid = (
            (1 - t) * uv[idx[0, 1:-1]]
            + (1 - s) * uv[idx[1:-1, 0]][:, None]
            - (1 - s) * (1 - t) * p[corner]
            + st * pole
        )
        start = len(uv) + len(positions)
        idx[1:-1, 1:-1] = np.arange(start, start + grid.size // 2).reshape(
            grid.shape[:2]
        )
        positions.extend(grid.reshape(-1, 2))
        influence.extend(st.ravel())
        faces.append(
            np.stack(
                (idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]), axis=2
            ).reshape(-1, 4)
        )
    quads = np.vstack(faces)
    points = np.vstack((uv, positions))
    weights = np.r_[np.zeros(len(uv)), influence]

    def distortion(offset):
        q = points[quads] + weights[quads, None] * offset
        sides = np.roll(q, -1, axis=1) - q
        lengths = np.linalg.norm(sides, axis=2)
        d = sides / np.maximum(1e-30, lengths[:, :, None])
        prev = np.roll(d, 1, axis=1)
        sine = prev[:, :, 0] * d[:, :, 1] - prev[:, :, 1] * d[:, :, 0]
        if sine.min() < 0.08:
            return np.inf
        aspect = lengths.max(axis=1) / lengths.min(axis=1)
        cost = np.log(aspect) - np.log(sine.min(axis=1))
        return np.mean(cost**2) + 0.25 * cost.max() ** 2

    offset = np.zeros(2)
    best = distortion(offset)
    step = np.median(np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1))
    for scale in (0.5, 0.25):
        origin = offset.copy()
        for axis in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            trial = origin + step * scale * np.asarray(axis)
            score = distortion(trial)
            if score < best:
                best, offset = score, trial
    if not np.isfinite(best):
        return
    fitted = points[len(uv) :] + weights[len(uv) :, None] * offset
    return uv, fitted, np.empty((0, 3), np.int32), quads, (), len(quads)


def taper_grid(uv, rim, corners, sizes, face_count):
    """Route whole rows through placed 3-to-1 or 3-to-2 transition blocks."""
    starts = np.flatnonzero(
        (sizes > np.roll(sizes, 2)) & (np.roll(sizes, 1) == np.roll(sizes, -1))
    )
    if not len(starts):
        return
    start = starts[0]
    wide, height, narrow, _ = np.roll(sizes, -start)
    changes = (wide - narrow + 1) // 2
    if (
        height < changes + 2
        or not 0.55 <= height * (wide + narrow) / face_count <= 1.55
    ):
        return
    corners = np.roll(corners, -start)
    bottom = rim[(corners[0] + np.arange(wide + 1)) % len(rim)]
    top = rim[(corners[3] - np.arange(narrow + 1)) % len(rim)]
    left = rim[(corners[0] - np.arange(height + 1)) % len(rim)]
    right = rim[(corners[1] + np.arange(height + 1)) % len(rim)]
    # Reserve a complete row against each guide. Space successive reductions
    # down the panel so neighboring rows can continue through different bays.
    reductions = np.zeros(height, int)
    levels = np.rint(np.linspace(1, height - 2, changes + 2)[1:-1]).astype(int)
    if len(np.unique(levels)) != changes:
        levels = 1 + np.arange(changes) * (height - 3) // max(1, changes - 1)
    reductions[levels] = 2
    if (wide - narrow) % 2:
        reductions[levels[-1]] = 1
    points = list(uv)
    triangles, quads = [], []
    lo = bottom
    for j, drop in enumerate(reductions):
        count = len(lo) - 1 - drop
        if j + 1 == height:
            hi = top
        else:
            s = np.linspace(0, 1, count + 1)[1:-1]
            t = (j + 1) / height
            row = np.zeros((len(s), 2))
            for path, weight in ((bottom, 1 - t), (top, t)):
                along = np.linspace(0, 1, len(path))
                row += weight * np.column_stack(
                    [np.interp(s, along, u) for u in uv[path].T]
                )
            for path, blend in ((left, 1 - s), (right, s)):
                row += blend[:, None] * (
                    uv[path[j + 1]] - (1 - t) * uv[path[0]] - t * uv[path[-1]]
                )
            idx = len(points)
            points.extend(row)
            hi = np.r_[left[j + 1], np.arange(idx, idx + len(row)), right[j + 1]]

        if drop:
            outer_span = min(3, len(lo) - 1)
            inner_span = outer_span - drop
            if inner_span <= 0:
                return
            a = np.array([points[v] for v in lo])
            b = np.array([points[v] for v in hi])
            # Match through-going columns on either side of the reduction.
            left_cost = np.cumsum(np.sum((a[: len(b)] - b) ** 2, axis=1))
            right_cost = np.cumsum(np.sum((a[drop:] - b) ** 2, axis=1)[::-1])[::-1]
            options = np.arange(len(hi) - inner_span)
            k = options[
                np.argmin(left_cost[options] + right_cost[options + inner_span])
            ]
        else:
            k, outer_span, inner_span = len(hi) - 1, 0, 0
        for i in range(len(hi) - 1):
            if i < k or i >= k + inner_span:
                col = i if i < k else i + drop
                quads.append((lo[col], lo[col + 1], hi[i + 1], hi[i]))
        if drop == 2:
            a, b, c, d = lo[k : k + 4]
            u, v = hi[k : k + 2]
            h = len(points)
            # Two interior three-edge stars terminate the excess columns.
            points.extend(
                (
                    0.5 * np.asarray(points[b])
                    + 0.5 * (2 * np.asarray(points[u]) + points[v]) / 3,
                    0.5 * np.asarray(points[c])
                    + 0.5 * (np.asarray(points[u]) + 2 * np.asarray(points[v])) / 3,
                )
            )
            quads.extend(
                ((a, b, h, u), (b, c, h + 1, h), (c, d, v, h + 1), (u, h, h + 1, v))
            )
        elif drop and outer_span == 3:
            a, b, c, d = lo[k : k + 4]
            u, v, w = hi[k : k + 3]
            quads.extend(((a, b, v, u), (c, d, w, v)))
            triangles.append((b, c, v))
        elif drop:
            a, b, c = lo[k : k + 3]
            u, v = hi[k : k + 2]
            quads.append((a, b, v, u))
            triangles.append((b, c, v))
        lo = hi
    return (
        uv,
        np.asarray(points[len(uv) :]).reshape(-1, 2),
        np.asarray(triangles, int).reshape(-1, 3),
        np.asarray(quads, int),
        (),
        len(quads),
    )


def corner_sectors(xyz, cells, edges, ids, guides, protected):
    """Count rows in the connected face fan between successive guide arms."""
    uses = np.bincount(ids.ravel(), minlength=len(edges))
    border = protected | (uses != 2)
    meaningful = guides | (uses == 1)
    degree = np.bincount(edges[meaningful].ravel(), minlength=len(xyz))
    start = np.flatnonzero(
        (meaningful[np.roll(ids, 1, axis=1)] & (degree[cells] >= 2)).ravel()
    )
    excess = np.zeros(cells.size)
    strength = np.zeros(cells.size)
    landing = np.zeros(len(xyz))
    if not len(start):
        return excess, strength, landing
    order = np.argsort(ids.ravel(), kind="stable")
    begin = np.r_[0, np.cumsum(uses)][:-1][uses == 2]
    a, b = order[begin], order[begin + 1]
    across = np.arange(cells.size)
    across[a], across[b] = b, a
    onward = 4 * (across // 4) + (across + 1) % 4
    p = xyz[cells]
    side = unit(np.roll(p, -1, axis=1) - p)
    angle = np.arccos(
        (-side * np.roll(side, 1, axis=1)).sum(axis=2).clip(-1, 1)
    ).ravel()
    normal = unit(np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]))
    active = np.arange(len(start))
    walk = start.copy()
    total = np.zeros(len(start))
    count = np.zeros(len(start), int)
    valid = np.zeros(len(start), bool)
    visited = []
    for _ in range(12):
        if not len(walk):
            break
        visited.append((walk, active))
        total[active] += angle[walk]
        count[active] += 1
        edge = ids.ravel()[walk]
        stop = border[edge]
        valid[active[stop]] = meaningful[edge[stop]]
        nxt = onward[walk]
        keep = ~stop & (cells.ravel()[walk] == cells.ravel()[nxt])
        keep &= (normal[start[active] // 4] * normal[nxt // 4]).sum(axis=1) > 0.87
        walk, active = nxt[keep], active[keep]
    units = total / (np.pi * 0.5)
    # A straight rail leaves both rows free to continue in the same direction.
    weight = np.clip((np.abs(units - 2) - 0.25) * 2, 0, 1) * valid
    for walk, active in visited:
        excess[walk] = count[active] - np.clip(units[active], 1, 5)
        strength[walk] = weight[active]
        opposite = cells[walk // 4, (walk + 2) % 4]
        np.maximum.at(landing, opposite, weight[active])
    landing[edges[border]] = 0
    return excess, strength, landing


def _fan_cost(q, normal, corners, group, degree):
    row = np.arange(len(q))
    delta = np.roll(q, -1, axis=1) - q
    length = np.linalg.norm(delta, axis=2)
    d = unit(delta)
    sine = (np.cross(np.roll(d, 1, axis=1), d) * normal[:, None]).sum(axis=2)
    aspect = length.max(axis=1) / np.maximum(length.min(axis=1), 1e-30)
    # The ideal angle at an n-pole is 360/n. Include distortion transferred
    # to all three other corners of each incident quad in the same score.
    u, v = d[row, corners], -d[row, (corners - 1) % 4]
    angle = np.arccos((u * v).sum(axis=1).clip(-1, 1))
    error = (angle - 2 * np.pi / degree[group]) ** 2 + np.log(aspect) ** 2
    error -= np.log(sine.min(axis=1).clip(1e-5, 1))
    error[sine.min(axis=1) <= 0.035] = np.inf
    worst = np.zeros(len(degree))
    np.maximum.at(worst, group, error)
    return worst + np.bincount(group, error) / degree


def fit_stars(xyz, cells, edges, ids, guides, protected, tracker, seeds):
    """Move an interior 3/5 star only when its projected one-ring improves."""
    _, _, landing = corner_sectors(xyz, cells, edges, ids, guides, protected)
    degree = np.bincount(edges.ravel(), minlength=len(xyz))
    active = (landing > 0) & np.isin(degree, [3, 5])
    if not active.any():
        return xyz, seeds
    xyz, seeds = xyz.copy(), seeds.copy()
    moved = 0
    # Color the conflict graph once. A 5-pole can share its fan with at
    # most 15 other centers, bounding the number of projected batches.
    faces, corners = np.nonzero(active[cells])
    ordered = np.argsort(cells[faces, corners], kind="stable")
    roots, first = np.unique(cells[faces, corners][ordered], return_index=True)
    colors = np.full(len(xyz), -1, int)
    for v, incident in zip(roots, np.split(faces[ordered], first[1:])):
        forbidden = set(colors[cells[incident]].ravel())
        # Give earlier neighbors the first distortion update. Cap the depth
        # on long chains using any available independent color.
        color = max(forbidden) + 1
        if color > 15:
            color = next(i for i in range(16) if i not in forbidden)
        colors[v] = color
    for color in range(colors.max() + 1):
        selected = colors == color
        faces, corners = np.nonzero(selected[cells])
        pole, group = np.unique(cells[faces, corners], return_inverse=True)
        fan = xyz[cells[faces]]
        row = np.arange(len(fan))
        center = xyz[pole]
        spokes = fan[row, (corners + 1) % 4] - center[group]
        normal = unit(np.cross(fan[:, 2] - fan[:, 0], fan[:, 3] - fan[:, 1]))
        centroid = np.zeros_like(center)
        np.add.at(centroid, group, spokes)
        centroid /= degree[pole, None]
        pitch = np.bincount(group, np.linalg.norm(spokes, axis=1)) / degree[pole]
        centroid *= np.minimum(
            1, 0.4 * pitch / np.maximum(np.linalg.norm(centroid, axis=1), 1e-30)
        )[:, None]

        best = _fan_cost(fan, normal, corners, group, degree[pole])
        parents = seeds[pole]
        for fraction in (1.0, 0.5):
            fit, tri = tracker.walk(center + fraction * centroid, parents)
            trial = fan.copy()
            trial[row, corners] = fit[group]
            error = _fan_cost(trial, normal, corners, group, degree[pole])
            take = (error < best - 1e-5) & (
                np.linalg.norm(fit - center, axis=1) <= 0.45 * pitch
            )
            best[take] = error[take]
            xyz[pole[take]], seeds[pole[take]] = fit[take], tri[take]
        moved += np.count_nonzero(np.any(xyz[pole] != center, axis=1))
    if moved:
        print(
            f"B-remesh respaced {moved:,} corner poles on their source sheets",
            flush=True,
        )
    return xyz, seeds

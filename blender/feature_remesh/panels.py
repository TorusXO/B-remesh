"""Close contour gaps on the cage and fill smooth, simply connected panels."""

import numpy as np

from .detail import unit
from .planner import Sets, edge_keys, edge_table


def close_gaps(xyz, edges, barrier, feature, normals, pitch):
    """Continue feature ends along connected cage edges up to another rail."""
    degree = np.bincount(edges[barrier].ravel(), minlength=len(xyz))
    ends = np.flatnonzero((degree == 1) & np.isin(np.arange(len(xyz)), edges[feature]))
    if not len(ends):
        return np.zeros(len(edges), bool)
    vertices = edges.ravel()
    order = np.argsort(vertices, kind="stable")
    toward = edges[:, ::-1].ravel()[order]
    incident = order // 2
    starts = np.r_[0, np.cumsum(np.bincount(vertices, minlength=len(xyz)))]
    delta = xyz[toward] - xyz[vertices[order]]
    length = np.linalg.norm(delta, axis=1)
    directions = unit(delta)
    proposals = []
    for end in ends:
        vertex = end
        indices = np.arange(starts[end], starts[end + 1])
        last = indices[barrier[incident[indices]]][0]
        heading = -directions[last]
        seen = {end, toward[last]}
        path = []
        distance = 0.0
        for _ in range(48):
            section = slice(starts[vertex], starts[vertex + 1])
            tangent = heading - normals[vertex] * (heading @ normals[vertex])
            alignment = directions[section] @ unit(tangent)
            best = starts[vertex] + int(np.argmax(alignment))
            if alignment.max() < 0.62:
                break
            nxt = toward[best]
            edge = incident[best]
            distance += length[best]
            if nxt in seen or barrier[edge] or distance > 42 * pitch:
                break
            path.append(edge)
            if degree[nxt]:
                proposals.append((distance, end, path))
                break
            seen.add(nxt)
            heading = unit(0.75 * tangent + 0.25 * directions[best])
            vertex = nxt
    virtual = np.zeros(len(edges), bool)
    joined = degree.copy()
    for _, end, path in sorted(proposals, key=lambda item: (item[0], item[1])):
        if joined[end] != 1:
            continue
        vertex = end
        for edge in path:
            a, b = edges[edge]
            nxt = b if a == vertex else a
            hit = joined[nxt] > 0
            virtual[edge] = True
            joined[vertex] += 1
            joined[nxt] += 1
            if hit:
                break
            vertex = nxt
    return virtual


def closed_regions(xyz, cells, edges, ids, feature):
    uses = np.bincount(ids.ravel(), minlength=len(edges))
    barrier = feature | (uses != 2)
    order = np.argsort(ids.ravel(), kind="stable")
    starts = np.r_[0, np.cumsum(uses)]
    shared = np.flatnonzero(uses == 2)
    left, right = order[starts[shared]] // 3, order[starts[shared] + 1] // 3
    q = xyz[cells]
    area_normal = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    normal = unit(area_normal)
    cosine = (normal[left] * normal[right]).sum(axis=1)
    barrier[shared] |= cosine < np.cos(np.deg2rad(18))
    vnorm = np.zeros_like(xyz)
    for corner in cells.T:
        np.add.at(vnorm, corner, area_normal)
    pitch = np.sqrt(0.5 * np.linalg.norm(area_normal, axis=1).mean())
    virtual = close_gaps(xyz, edges, barrier, feature, unit(vnorm), pitch)
    blocked = barrier | virtual
    sets = Sets(len(cells))
    # Finish broad curved regions with chart cuts. All triangles in a chart
    # must admit a common projection, including gentle bends around a limb.
    low, high = normal.copy(), normal.copy()
    free = np.flatnonzero(~blocked[shared])
    for j in free[np.argsort(-cosine[free], kind="stable")]:
        a, b = sets.root(left[j]), sets.root(right[j])
        if a == b:
            continue
        lo, hi = np.minimum(low[a], low[b]), np.maximum(high[a], high[b])
        extent = hi - lo
        if extent @ extent < 0.72**2:
            sets.parent[b] = a
            low[a], high[a] = lo, hi
    labels = np.fromiter(
        (sets.root(i) for i in range(len(cells))), dtype=np.int32, count=len(cells)
    )
    return labels, blocked, virtual


def _chart_grid(
    points, loop, flags, normal, ntri, orientation, triangles=None, matched_only=False
):
    """Four contour sides bound a Coons grid. Edge-count transitions stay in its collar."""
    axes = np.eye(3)
    u = unit(np.cross(axes[np.argmin(np.abs(normal))], normal))
    basis = np.column_stack((u, np.cross(normal, u)))
    uv = (points - points[loop[0]]) @ basis
    rim = uv[loop]
    sides = np.roll(rim, -1, axis=0) - rim
    lengths = np.linalg.norm(sides, axis=1)
    if lengths.min() <= 1e-12 * lengths.sum():
        return
    angle = np.arctan2(sides[:, 1], sides[:, 0])
    # The longest consistent outline directions establish the row axes.
    phase = np.sum(lengths * (1 + 3 * flags) * np.exp(4j * angle))
    theta = np.angle(phase) / 4
    if orientation == "principal":
        center = np.average(rim, axis=0, weights=lengths)
        moment = ((rim - center) * lengths[:, None]).T @ (rim - center)
        _, axis = np.linalg.eigh(moment)
        theta = np.arctan2(axis[1, -1], axis[0, -1])
    elif orientation in ("left", "right"):
        theta += np.deg2rad(15 if orientation == "left" else -15)
    frame = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    coords = rim @ frame
    span = np.ptp(coords, axis=0)
    if min(span) <= 1e-8 * max(span):
        return
    coords = (coords - coords.mean(axis=0)) / span
    signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    corners = np.argmax(coords @ signs.T, axis=0)
    sizes = (np.roll(corners, -1) - corners) % len(loop)
    if sizes.min() < 1 or sizes.sum() != len(loop):
        return
    chains = [loop[(c + np.arange(s + 1)) % len(loop)] for c, s in zip(corners, sizes)]
    arc = [
        np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(uv[side], axis=0), axis=1))]
        for side in chains
    ]
    across, up = 0.5 * (np.array([a[-1] for a in arc[:2]]) + [a[-1] for a in arc[2:]])
    desired = 0.53 * ntri
    nu, nv = np.maximum(
        3, np.rint(np.sqrt(desired * np.array([across / up, up / across]))).astype(int)
    )
    matched = (
        sizes[0] == sizes[2]
        and sizes[1] == sizes[3]
        and 0.70 * desired <= sizes[0] * sizes[1] <= 1.45 * desired
    )
    if matched_only and not matched:
        return
    if matched:
        nu, nv = sizes[:2]
    if min(nu, nv) < 3 or nu * nv > 1.6 * desired or max(nu, nv) > 128:
        return
    s, t = np.arange(1, nu) / nu, np.arange(1, nv) / nv

    def sample(i, fractions):
        a = arc[i] / arc[i][-1]
        return np.column_stack(
            [np.interp(fractions, a, coord) for coord in uv[chains[i]].T]
        )

    physical_uv = uv
    if triangles is not None:
        from .charts import UnsupportedChart
        from .patch_layout import disk_embedding

        # A gently convex parameter rectangle keeps points inside concave
        # source outlines. Map its lattice back through this disk's triangles.
        rect = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        boundary = np.zeros_like(rim)
        for i, n in enumerate(sizes):
            fraction = arc[i][:-1, None] / arc[i][-1]
            side = rect[(i + 1) % 4] - rect[i]
            outward = np.array([side[1], -side[0]])
            boundary[(corners[i] + np.arange(n)) % len(loop)] = (
                rect[i] + fraction * side + 0.07 * np.sin(np.pi * fraction) * outward
            )
        try:
            uv = disk_embedding(points, triangles, loop, boundary)
        except UnsupportedChart:
            return
    a, b, c, d = uv[loop[corners]]
    S, T = s[None, :, None], t[:, None, None]
    bottom, top = sample(0, s), sample(2, 1 - s)
    left, right = sample(3, 1 - t), sample(1, t)
    bilinear = (1 - T) * ((1 - S) * a + S * b) + T * ((1 - S) * d + S * c)
    interior = (
        (1 - T) * bottom
        + T * top
        + (1 - S) * left[:, None]
        + S * right[:, None]
        - bilinear
    ).reshape(-1, 2)
    if triangles is not None:
        interior = _interpolate(uv, triangles, physical_uv, interior)
        if interior is None:
            return
        uv = physical_uv
    g = np.arange(len(points), len(points) + len(interior)).reshape(nv - 1, nu - 1)
    quads = (
        np.stack((g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1]), axis=2)
        .reshape(-1, 4)
        .tolist()
    )
    triangles = []
    inner = (g[0], g[:, -1], g[-1, ::-1], g[::-1, 0])
    inner_loop = np.concatenate([side[:-1] for side in inner])
    if sizes.min() == 1:
        band = _transition_band(np.vstack((uv, interior)), loop, inner_loop)
        if band is None:
            return
        triangles, collar = band
        return (
            uv,
            interior,
            triangles,
            np.vstack((quads, collar)),
            inner_loop,
            len(quads),
        )
    for i, (side, line) in enumerate(zip(chains, inner)):
        quads.append([side[0], side[1], line[0], chains[i - 1][-2]])
        outer = side[1:-1]
        m, n = len(outer) - 1, len(line) - 1
        j = k = 0
        while j < m or k < n:
            # Keep the corner-to-corner ordering, consuming an extra edge on
            # just one side wherever the two chains have different counts.
            if j < m and k < n and abs((j + 1) / m - (k + 1) / n) < 0.51 / min(m, n):
                quads.append([outer[j], outer[j + 1], line[k + 1], line[k]])
                j += 1
                k += 1
            elif j < m and (k == n or (j + 1) / m < (k + 1) / n):
                triangles.append([outer[j], outer[j + 1], line[k]])
                j += 1
            else:
                triangles.append([outer[j], line[k + 1], line[k]])
                k += 1
    return (
        uv,
        interior,
        np.array(triangles, dtype=np.int32).reshape(-1, 3),
        np.asarray(quads, dtype=np.int32),
        inner_loop,
        (nu - 2) * (nv - 2),
    )


def _det(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _corner_quality(uv, faces):
    sides = np.roll(uv[faces], -1, axis=1) - uv[faces]
    length = np.linalg.norm(sides, axis=2)
    return (
        _det(np.roll(sides, 1, axis=1), sides)
        / np.maximum(1e-30, length * np.roll(length, 1, axis=1))
    ).min(axis=1)


def _simple_loop(src, dst):
    if (
        not len(src)
        or len(np.unique(src)) != len(src)
        or not np.array_equal(np.sort(src), np.sort(dst))
    ):
        return
    following = dict(zip(src, dst))
    loop = [src[0]]
    while (nxt := following[loop[-1]]) != loop[0]:
        loop.append(nxt)
    if len(loop) == len(src):
        return np.array(loop)


def _inscribed_grid(points, tri, loop, flags, normal):
    """Fit straight parallel runs inside a panel with uneven end shapes."""
    u = unit(np.cross(np.eye(3)[np.argmin(np.abs(normal))], normal))
    uv = (points - points[loop[0]]) @ np.column_stack((u, np.cross(normal, u)))
    side = uv[np.roll(loop, -1)] - uv[loop]
    length = np.linalg.norm(side, axis=1)
    phase = np.sum(
        length * (1 + 5 * flags) * np.exp(4j * np.arctan2(side[:, 1], side[:, 0]))
    )
    theta = np.angle(phase) / 4
    frame = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    outer = uv[loop] @ frame
    q = uv[tri]
    area = 0.5 * _det(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]).sum()
    pitch = np.sqrt(area / (0.55 * len(tri)))
    dims = np.ceil(np.ptp(outer, axis=0) / pitch).astype(int)
    if min(dims) < 2 or np.prod(dims) > 4 * len(tri):
        return
    xx, yy = np.meshgrid(np.arange(dims[0]), np.arange(dims[1]))
    grid = (np.column_stack((xx.ravel(), yy.ravel())) - 0.5 * (dims - 1)) * pitch + (
        outer.max(0) + outer.min(0)
    ) / 2
    # Use row batches to bound memory for long, densely sampled boundaries.
    a, b = outer, np.roll(outer, -1, axis=0)
    delta = b - a
    length_squared = np.maximum((delta * delta).sum(axis=1), 1e-30)
    delta_y = np.where(delta[:, 1] != 0, delta[:, 1], 1)
    batch_size = max(1, 65536 // len(a))
    valid = np.zeros(len(grid), bool)
    for start in range(0, len(grid), batch_size):
        batch = grid[start : start + batch_size]
        d = batch[:, None] - a
        t = np.clip(
            (d * delta).sum(axis=2) / length_squared,
            0,
            1,
        )
        distance2 = ((d - t[:, :, None] * delta) ** 2).sum(axis=2).min(axis=1)
        cross = (a[:, 1] > batch[:, 1, None]) != (b[:, 1] > batch[:, 1, None])
        xhit = a[:, 0] + d[:, :, 1] * delta[:, 0] / delta_y
        inside = np.count_nonzero(cross & (xhit > batch[:, 0, None]), axis=1) % 2 == 1
        valid[start : start + len(batch)] = inside & (distance2 > (0.38 * pitch) ** 2)
    g = np.arange(len(grid)).reshape(xx.shape)
    core = np.stack((g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1]), axis=2).reshape(
        -1, 4
    )
    core = core[valid[core].all(axis=1)]
    if len(core) < max(3, 0.12 * len(tri)):
        return
    used, inv = np.unique(core, return_inverse=True)
    core = inv.reshape(-1, 4) + len(points)
    grid = grid[used] @ frame.T
    _, ids = edge_table(core)
    rim = np.bincount(ids.ravel())[ids] == 1
    inner = _simple_loop(core[rim], np.roll(core, -1, axis=1)[rim])
    if inner is None:
        return
    band = _transition_band(np.vstack((uv, grid)), loop, inner)
    if band is not None:
        triangles, collar = band
        return uv, grid, triangles, np.vstack((core, collar)), inner, len(core)


def _transition_band(uv, outside, inside):
    """Triangulate a concave transition band and join its compatible pairs."""
    from mathutils.geometry import delaunay_2d_cdt

    rim = np.r_[outside, inside]
    contours = [list(range(len(outside))), list(range(len(outside), len(rim)))]
    tol = 1e-7 * max(np.ptp(uv[rim], axis=0))
    _, _, faces, vertices, _, owners = delaunay_2d_cdt(
        uv[rim].tolist(), [], contours, 1, tol
    )
    if len(vertices) != len(rim) or any(len(v) != 1 for v in vertices):
        return
    tri = [
        face
        for face, owners_ in zip(faces, owners)
        if 0 in owners_ and 1 not in owners_
    ]
    if len(tri) != len(rim) or any(len(face) != 3 for face in tri):
        return
    tri = rim[np.array(vertices).ravel()[tri]]
    edges, ids = edge_table(tri)
    uses = np.bincount(ids.ravel())
    boundary = np.sort(
        np.r_[
            edge_keys(outside, np.roll(outside, -1)),
            edge_keys(inside, np.roll(inside, -1)),
        ]
    )
    if uses.max() != 2 or not np.array_equal(edge_keys(*edges[uses == 1].T), boundary):
        return
    order = np.argsort(ids.ravel(), kind="stable")
    start = np.r_[0, np.cumsum(uses)][:-1][uses == 2]
    a, b = order[start], order[start + 1]
    f, i = a // 3, a % 3
    g, j = b // 3, b % 3
    rings = np.column_stack(
        (tri[f, (i + 1) % 3], tri[f, (i + 2) % 3], tri[f, i], tri[g, (j + 2) % 3])
    )
    side = np.linalg.norm(np.roll(uv[rings], -1, axis=1) - uv[rings], axis=2)
    score = (
        _corner_quality(uv, rings)
        * side.min(axis=1)
        / np.maximum(side.max(axis=1), 1e-30)
    )
    used = np.zeros(len(tri), bool)
    paired = []
    for k in np.argsort(-score, kind="stable"):
        if score[k] < 0.1:
            break
        if not (used[f[k]] or used[g[k]]):
            used[f[k]] = used[g[k]] = True
            paired.append(k)
    return tri[~used], rings[paired]


def _interpolate(uv, triangles, values, query):
    # The positive projected triangles form a height field over this disk.
    # Only search within the patch so adjacent layers cannot exchange samples.
    from mathutils.bvhtree import BVHTree

    p = np.column_stack((uv, np.zeros(len(uv))))
    tree = BVHTree.FromPolygons(p.tolist(), triangles.tolist(), all_triangles=True)
    hit = [tree.find_nearest((u, v, 0)) for u, v in query]
    tolerance = 1e-5 * max(np.ptp(uv, axis=0))
    if any(h[2] is None or h[3] > tolerance for h in hit):
        return
    idx = triangles[[h[2] for h in hit]]
    a, b, c = uv[idx].transpose(1, 0, 2)
    area = _det(b - a, c - a)
    if np.any(area <= 0):
        return
    v = _det(query - a, c - a) / area
    w = _det(b - a, query - a) / area
    if values.ndim > 1:
        v, w = v[:, None], w[:, None]
    return (
        (1 - v - w) * values[idx[:, 0]] + v * values[idx[:, 1]] + w * values[idx[:, 2]]
    )


def _fill(
    xyz,
    tri,
    rim,
    flags,
    pitch,
    orientation="contour",
    harmonic=False,
    matched_only=False,
):
    pts = xyz[tri]
    area_normals = np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0])
    normal = unit(area_normals.sum(axis=0))
    if (area_normals @ normal <= 0).any():
        return
    if orientation == "star":
        from .poles import corner_grid

        u = unit(np.cross(np.eye(3)[np.argmin(np.abs(normal))], normal))
        uv = (xyz - xyz[rim[0]]) @ np.column_stack((u, np.cross(normal, u)))
        chart = corner_grid(uv, rim, flags, len(tri))
    elif orientation == "inscribed":
        chart = _inscribed_grid(xyz, tri, rim, flags, normal)
    else:
        chart = _chart_grid(
            xyz,
            rim,
            flags,
            normal,
            len(tri),
            orientation,
            tri if harmonic else None,
            matched_only,
        )
    if chart is None:
        return
    uv, grid, new_tri, quads, inner_loop, core_count = chart
    core = quads[:core_count]
    all_uv = np.vstack((uv, grid))
    quality = _corner_quality(all_uv, quads)
    if orientation == "star" and (_corner_quality(all_uv, new_tri) < 0.035).any():
        return
    if matched_only and (len(new_tri) or quality.min() < 0.60):
        return
    bad = quality < 0.035
    if bad[:core_count].any():
        return
    if bad.any():
        # A concave rim corner can require a transition even when the two
        # adjoining sides have equal counts. Keep the interior grid intact.
        folded = quads[bad]
        first = folded[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
        second = folded[:, [1, 2, 3, 1, 3, 0]].reshape(-1, 3)
        replace = _corner_quality(all_uv, first).reshape(-1, 2).min(
            axis=1
        ) < _corner_quality(all_uv, second).reshape(-1, 2).min(axis=1)
        first[np.repeat(replace, 2)] = second[np.repeat(replace, 2)]
        new_tri = np.vstack((new_tri, first))
        quads = quads[~bad]
    if (_corner_quality(all_uv, new_tri) < 0.02).any():
        band = _transition_band(all_uv, rim, inner_loop)
        if band is None:
            return
        new_tri, collar = band
        if (_corner_quality(all_uv, new_tri) < 0.02).any():
            return
        quads = np.vstack((core, collar))
    # The triangle/quad cage receives one midpoint per edge and one center
    # per face. Lift these samples here, while their original sheet is known.
    groups = (new_tri, quads)
    keys, inverse = np.unique(
        np.concatenate([edge_keys(f, np.roll(f, -1, axis=1)).ravel() for f in groups]),
        return_inverse=True,
    )
    endpoints = np.column_stack((keys >> 32, keys & 0xFFFFFFFF)).astype(np.int32)
    queries = np.vstack(
        (
            grid,
            all_uv[endpoints].mean(axis=1),
            *(all_uv[f].mean(axis=1) for f in groups),
        )
    )
    height = (xyz - xyz[rim[0]]) @ normal
    lift = _interpolate(uv, tri, height, queries)
    if lift is None:
        return
    tiles = []
    offset = len(all_uv) + len(keys)
    for f, idx in zip(groups, np.split(inverse, [new_tri.size])):
        mid = idx.reshape(f.shape) + len(all_uv)
        centers = np.broadcast_to(np.arange(offset, offset + len(f))[:, None], f.shape)
        tiles.extend(
            (
                np.stack((f, mid, centers), axis=2).reshape(-1, 3),
                np.stack((f, centers, np.roll(mid, 1, axis=1)), axis=2).reshape(-1, 3),
            )
        )
        offset += len(f)
    # Check the actual lifted cage against both vertices and face centers.
    samples = np.vstack((uv, uv[tri].mean(axis=1)))
    wanted = np.r_[height, height[tri].mean(axis=1)]
    actual = _interpolate(
        np.vstack((uv, queries)), np.vstack(tiles), np.r_[height, lift], samples
    )
    if actual is None or np.max(np.abs(actual - wanted)) > 0.38 * pitch:
        return
    u = unit(np.cross(np.eye(3)[np.argmin(np.abs(normal))], normal))
    origin = xyz[rim[0]]
    lifted = (
        origin + queries @ np.stack((u, np.cross(normal, u))) + lift[:, None] * normal
    )
    added, midpoints, tri_centers, quad_centers = np.split(
        lifted, np.cumsum([len(grid), len(keys), len(new_tri)])
    )
    return added, new_tri, quads, endpoints, midpoints, tri_centers, quad_centers


def plan_panels(xyz, tri, outlines, pitch):
    edges, ids = edge_table(tri)
    feature = np.isin(edge_keys(*edges.T), edge_keys(*outlines.T))
    labels, blocked, virtual = closed_regions(xyz, tri, edges, ids, feature)
    panel_border = feature | virtual
    order = np.argsort(labels, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(labels[order])) + 1)
    accepted = np.zeros(len(tri), bool)
    points, triangles, quads = [], [], []
    edges_out, midpoints, tri_centers, quad_centers = [], [], [], []
    offset = len(xyz)
    star_count = 0
    for faces in groups:
        if not 14 <= len(faces) <= 4096:
            continue
        vs, local = np.unique(tri[faces], return_inverse=True)
        es, inverse, counts = np.unique(
            ids[faces], return_inverse=True, return_counts=True
        )
        if len(vs) - len(es) + len(faces) != 1 or blocked[es[counts == 2]].any():
            continue
        local = local.reshape(-1, 3)
        boundary = (counts[inverse] == 1).reshape(-1, 3)
        src, dst = local[boundary], np.roll(local, -1, axis=1)[boundary]
        sides = ids[faces][boundary]
        if not panel_border[sides].any():
            continue
        rim = _simple_loop(src, dst)
        if rim is None:
            continue
        edge_flag = dict(zip(src, feature[sides]))
        flags = np.array([edge_flag[v] for v in rim])
        patch = xyz[vs]
        result = _fill(patch, local, rim, flags, pitch, orientation="star")
        if result is None:
            result = _fill(patch, local, rim, flags, pitch, matched_only=True)
        else:
            star_count += 1
        if result is None:
            for orientation, harmonic in (
                ("inscribed", False),
                ("contour", False),
                ("principal", False),
                ("contour", True),
                ("principal", True),
                ("left", False),
                ("right", False),
            ):
                result = _fill(patch, local, rim, flags, pitch, orientation, harmonic)
                if result is not None:
                    break
        if result is None:
            continue
        new, three, four, ends, mids, tc, qc = result
        mapping = np.r_[vs, np.arange(offset, offset + len(new))]
        offset += len(new)
        points.append(new)
        triangles.append(mapping[three])
        quads.append(mapping[four])
        edges_out.append(mapping[ends])
        midpoints.append(mids)
        tri_centers.append(tc)
        quad_centers.append(qc)
        accepted[faces] = True
    if not points:
        return
    print(
        f"B-remesh filled {len(points):,} closed panels ({star_count:,} planned pole layouts) across {accepted.sum():,} cage triangles; traced {virtual.sum():,} closure edges",
        flush=True,
    )
    return (
        accepted,
        np.vstack(points),
        np.vstack(triangles),
        np.vstack(quads),
        np.vstack(edges_out),
        np.vstack(midpoints),
        np.vstack(tri_centers),
        np.vstack(quad_centers),
    )

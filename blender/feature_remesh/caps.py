"""Orient regular cap grids in a chosen coordinate frame, retaining the rim."""

from collections import Counter, defaultdict

import numpy as np
from mathutils.bvhtree import BVHTree

from .bridge import edge_key
from .charts import region_labels


def cap_plane(contour, frame):
    if len(contour) < 12:
        return None
    local = contour - contour.mean(axis=0)
    _, s, _ = np.linalg.svd(local, full_matrices=False)
    if s[1] < 0.6 * s[0] or s[2] > 0.22 * s[1]:
        return None
    radius = np.linalg.norm(local, axis=1)
    if radius.std() > 0.23 * radius.mean():
        return None
    projected = local @ frame.T
    normal = np.cross(projected, np.roll(projected, -1, axis=0)).sum(axis=0)
    if np.linalg.norm(normal) < 1e-12 * np.max(np.abs(projected)) ** 2:
        return None
    return np.delete(frame, np.argmax(abs(normal)), axis=0)


def cap_start(contour, corners, projection):
    """Choose a phase whose four side chords follow the projected axes."""
    xy = contour @ projection.T
    chords = np.stack(
        [
            np.roll(xy, -b, axis=0) - np.roll(xy, -a, axis=0)
            for a, b in zip(corners, corners[1:] + [0])
        ],
        axis=1,
    )
    dirs = chords / np.maximum(1e-30, np.linalg.norm(chords, axis=2, keepdims=True))
    horizontal = np.abs(dirs[:, ::2, 0]).sum(axis=1) + np.abs(dirs[:, 1::2, 1]).sum(
        axis=1
    )
    vertical = np.abs(dirs[:, ::2, 1]).sum(axis=1) + np.abs(dirs[:, 1::2, 0]).sum(
        axis=1
    )
    return -int(np.argmax(np.maximum(horizontal, vertical)))


def cap_grid(faces):
    """Peel regular collars and recover the rectangular grid by opposite edges."""
    owners = defaultdict(set)
    for i, face in enumerate(faces):
        for a, b in zip(face, face[1:] + face[:1]):
            owners[edge_key(a, b)].add(i)
    if any(len(ids) > 2 for ids in owners.values()):
        return None
    next_vertex = {}
    for face in faces:
        for a, b in zip(face, face[1:] + face[:1]):
            if len(owners[edge_key(a, b)]) == 1:
                if a in next_vertex:
                    return None
                next_vertex[a] = b
    if len(next_vertex) < 12:
        return None
    start = next(iter(next_vertex))
    outer = []
    v = start
    while v in next_vertex:
        outer.append(v)
        v = next_vertex.pop(v)
    if v != start or next_vertex:
        return None
    remaining = set(range(len(faces)))
    rings = [outer]

    def opposite(a, b):
        ids = owners[edge_key(a, b)] & remaining
        if len(ids) != 1:
            return None
        i = next(iter(ids))
        face = faces[i]
        k = face.index(a)
        if face[(k + 1) % 4] != b:
            return None
        return i, face[(k + 3) % 4], face[(k + 2) % 4]

    while remaining:
        ring = rings[-1]
        links = [opposite(a, b) for a, b in zip(ring, ring[1:] + ring[:1])]
        if any(link is None for link in links):
            return None
        visits = Counter(i for i, _, _ in links)
        if len(visits) != len(ring):
            break
        if any(
            link[2] != links[(k + 1) % len(ring)][1] for k, link in enumerate(links)
        ):
            return None
        inner = [link[1] for link in links]
        if len(set(inner)) != len(inner):
            return None
        remaining.difference_update(visits)
        rings.append(inner)
    if len(rings) < 2 or not remaining:
        return None
    degree = Counter(v for i in remaining for v in faces[i])
    corners = [k for k, v in enumerate(ring) if degree[v] == 1]
    if len(corners) != 4:
        return None
    offset = corners[0]
    rings = [r[offset:] + r[:offset] for r in rings]
    w, h = np.diff(corners)[:2]
    if w < 2 or h < 2 or w * h != len(remaining):
        return None
    grid = [rings[-1][: w + 1]]
    for _ in range(h):
        row = grid[-1]
        links = [opposite(a, b) for a, b in zip(row, row[1:])]
        if any(link is None for link in links):
            return None
        if any(a[2] != b[1] for a, b in zip(links, links[1:])):
            return None
        remaining.difference_update(link[0] for link in links)
        grid.append([links[0][1]] + [link[2] for link in links])
    if remaining:
        return None
    return np.array(rings), np.array(grid)


def fit_cap(xyz, faces, rings, grid, source_triangles, projection):
    source_xy = source_triangles @ projection.T
    e1, e2 = source_xy[:, 1] - source_xy[:, 0], source_xy[:, 2] - source_xy[:, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    if not (np.all(det > 0) or np.all(det < 0)):
        return False
    norm = np.max(np.ptp(source_xy.reshape(-1, 2), axis=0))
    plane = np.column_stack((source_xy.reshape(-1, 2), np.zeros(3 * len(det))))
    tree = BVHTree.FromPolygons(
        plane, np.arange(len(plane)).reshape(-1, 3), all_triangles=True
    )
    xy = xyz @ projection.T
    core = xy[grid]
    along = core[:, -1].mean(axis=0) - core[:, 0].mean(axis=0)
    u = int(np.argmax(abs(along)))
    v = 1 - u
    # Median row/column spacing retains the density chosen during relaxation.
    target = np.empty_like(core)
    target[:, :, u] = np.median(core[:, :, u], axis=0)[None, :]
    target[:, :, v] = np.median(core[:, :, v], axis=1)[:, None]
    grid_ids = grid.ravel()
    core_rim = np.concatenate(
        (target[0, :-1], target[:-1, -1], target[-1, :0:-1], target[:0:-1, 0])
    )
    movable = np.concatenate((rings[1:-1].ravel(), grid_ids))
    outer = xy[rings[0]]
    faces = np.asarray(faces)
    direction = np.sign(np.median(det))
    tangent = np.roll(core_rim, -1, axis=0) - core_rim
    tangent /= np.maximum(1e-25, np.linalg.norm(tangent, axis=1, keepdims=True))
    tangent += np.roll(tangent, 1, axis=0)
    outward = direction * np.column_stack((tangent[:, 1], -tangent[:, 0]))
    outward /= np.maximum(1e-25, np.linalg.norm(outward, axis=1, keepdims=True))
    for scale in (1.0, 0.94, 0.88, 0.82, 0.76, 0.70, 0.64, 0.58):
        center = target.mean(axis=(0, 1))
        inner = center + scale * (core_rim - center)
        trial = xy.copy()
        trial[grid] = center + scale * (target - center)
        for k, ring in enumerate(rings[1:-1], 1):
            t = k / (len(rings) - 1)
            # Leave the rectangle along its outward normals, then turn toward
            # the fixed boundary. This gives the corner quads room to fan out.
            delta = outer - inner
            offset = outward * np.linalg.norm(delta, axis=1, keepdims=True)
            trial[ring] = inner + (1 - t) * ((1 - t) * delta + t * offset)
        sides = np.roll(trial[faces], -1, axis=1) - trial[faces]
        prev = np.roll(sides, 1, axis=1)
        turns = direction * (
            prev[:, :, 0] * sides[:, :, 1] - prev[:, :, 1] * sides[:, :, 0]
        )
        if turns.min() <= norm**2 * 1e-10:
            continue
        lifted = []
        for point in trial[movable]:
            hit, _, i, dist = tree.find_nearest((*point, 0.0))
            if hit is None or dist > norm * 1e-5:
                break
            x, y = point - source_xy[i, 0]
            s = (x * e2[i, 1] - y * e2[i, 0]) / det[i]
            t = (e1[i, 0] * y - e1[i, 1] * x) / det[i]
            a, b, c = source_triangles[i]
            lifted.append(a + s * (b - a) + t * (c - a))
        if len(lifted) == len(movable):
            candidate = xyz.copy()
            candidate[movable] = lifted
            edges = np.roll(candidate[faces], -1, axis=1) - candidate[faces]
            normals = np.cross(np.roll(edges, 1, axis=1), edges)
            if np.any((normals * normals.sum(axis=1, keepdims=True)).sum(axis=2) <= 0):
                continue
            xyz[movable] = lifted
            return True
    return False


def align_caps(mesh, source, frame):
    if frame is None:
        return
    labels = region_labels(mesh)
    groups = defaultdict(list)
    for f in mesh.polygons:
        groups[labels[f.index], f.material_index].append(f)
    sources = defaultdict(list)
    source_labels = region_labels(source)
    source.calc_loop_triangles()
    for tri in source.loop_triangles:
        i = tri.polygon_index
        sources[source_labels[i], source.polygons[i].material_index].append(
            tri.vertices[:]
        )
    source_points = np.asarray([v.co[:] for v in source.vertices])
    xyz = np.asarray([v.co[:] for v in mesh.vertices])
    locked = mesh.attributes.get(".b_remesh_constraint")
    updated = False
    for key, polys in groups.items():
        faces = [tuple(f.vertices) for f in polys]
        if not sources[key] or any(len(f) != 4 for f in faces):
            continue
        layout = cap_grid(faces)
        if layout is None:
            continue
        rings, grid = layout
        projection = cap_plane(xyz[rings[0]], frame)
        if projection is None:
            continue
        edges = Counter(mesh.loops[l].edge_index for f in polys for l in f.loop_indices)
        if any(n == 2 and locked and locked.data[e].value for e, n in edges.items()):
            continue
        updated |= fit_cap(
            xyz, faces, rings, grid, source_points[sources[key]], projection
        )
    if updated:
        mesh.vertices.foreach_set(
            "co", np.ascontiguousarray(xyz, dtype=np.float32).ravel()
        )
        mesh.update()

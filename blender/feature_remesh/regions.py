"""Fit an existing quad surface to a network of sculpt face-set boundaries."""

from collections import Counter, defaultdict

import bmesh
import numpy as np
from mathutils.bvhtree import BVHTree

from .bridge import GUIDE
from .charts import curvature_spacing, native_field_solver, region_labels


def fit_regions(
    source, mesh, options, engine, *, fair_guides=True, target=None, adaptive=0, tree=None
):
    """Keep the junction graph, fair each separator and fit quads on both sides."""
    cells = np.asarray([f.vertices[:] for f in mesh.polygons], dtype=np.int32)
    rest = np.asarray([v.co[:] for v in mesh.vertices])
    positions = rest.copy()
    normals = np.asarray([f.normal[:] for f in mesh.polygons])
    labels = region_labels(mesh)
    face_counts = Counter(labels)
    if tree is None:
        source.calc_loop_triangles()
        tree = BVHTree.FromPolygons(
            [v.co for v in source.vertices],
            [t.vertices[:] for t in source.loop_triangles],
            all_triangles=True,
        )
    edge_uses = defaultdict(list)
    for f in mesh.polygons:
        for j, loop in enumerate(f.loop_indices):
            edge_uses[mesh.loops[loop].edge_index].append(
                (f.index, loop, f.loop_indices[(j + 1) % 4])
            )
    fixed = np.zeros(len(rest), dtype=bool)
    if len(mesh.vertices) != len(set(cells.ravel())):
        fixed[:] = True
        fixed[cells.ravel()] = False
    # Tiny painted islands can lose their footprint under unconstrained fairing.
    for f in mesh.polygons:
        if face_counts[labels[f.index]] <= 4:
            fixed[cells[f.index]] = True
    crease, guide = mesh.attributes.get("crease_edge"), mesh.attributes.get(GUIDE)
    graph = defaultdict(list)
    # Face Sets 2 Materials creates these exact slots. A converted border
    # shares the paint curve, so it moves with the curve while keeping its ID.
    converted = {
        label: mesh.materials.find(f"Face Set {label}") for label in set(labels)
    }
    constrained = []
    neighbors = []
    links = []
    layout_edges = mesh.attributes.get(".b_remesh_constraint")
    for edge in mesh.edges:
        a, b = edge.vertices
        uses = edge_uses[edge.index]
        hard = (
            edge.use_seam
            or edge.use_edge_sharp
            or len(uses) != 2
            or (crease and crease.data[edge.index].value > 0)
            or (guide and guide.data[edge.index].value)
        )
        if len(uses) == 2:
            (f, l, r), (g, s, t) = uses
            if mesh.loops[l].vertex_index != mesh.loops[t].vertex_index:
                raise ValueError("The painted surface has inconsistent face winding.")
            hard = hard or (options.hard_edges and normals[f] @ normals[g] < 0.70710678)
            hard = hard or (
                options.materials
                and mesh.polygons[f].material_index != mesh.polygons[g].material_index
                and (
                    mesh.polygons[f].material_index != converted[labels[f]]
                    or mesh.polygons[g].material_index != converted[labels[g]]
                )
            )
            hard = hard or any(
                (uv.uv[l].vector - uv.uv[t].vector).length_squared > 1e-10
                or (uv.uv[r].vector - uv.uv[s].vector).length_squared > 1e-10
                for uv in mesh.uv_layers
            )
            if options.normals:
                hard = hard or any(
                    (
                        mesh.corner_normals[i].vector - mesh.corner_normals[j].vector
                    ).length_squared
                    > 1e-8
                    for i, j in ((l, t), (r, s))
                )
            if layout_edges is not None:
                hard = (
                    layout_edges.data[edge.index].value
                    or edge.use_seam
                    or edge.use_edge_sharp
                    or (crease and crease.data[edge.index].value)
                    or (guide and guide.data[edge.index].value)
                )
            if labels[f] != labels[g]:
                pair = tuple(sorted((labels[f], labels[g])))
                graph[a].append((b, pair))
                graph[b].append((a, pair))
            if not hard and labels[f] == labels[g]:
                neighbors.append((f, g))
                links.append((a, b))
                continue
        if hard:
            fixed[[a, b]] = True
        constrained.extend((f, a, b) for f, _, _ in uses)

    def corner_areas(points):
        side = np.roll(points[cells], -1, axis=1) - points[cells]
        return np.einsum(
            "fki,fi->fk", np.cross(np.roll(side, 1, axis=1), side), normals
        )

    def aspect(points):
        lengths = np.linalg.norm(
            np.roll(points[cells], -1, axis=1) - points[cells], axis=2
        )
        return lengths.max(axis=1) / np.maximum(1e-30, lengths.min(axis=1))

    aspect_limit = np.maximum(3.0, aspect(rest)) * (1 + 1e-6)

    def projected_step(delta):
        active = np.flatnonzero(np.any(delta != 0, axis=1))
        if not len(active):
            return
        trial = positions.copy()
        for i in active:
            hit = tree.find_nearest(positions[i] + delta[i])[0]
            if hit is not None:
                trial[i] = hit
        # Backtrack in the affected one-rings. A failed move must not fold
        # a neighboring cell after another vertex has been rolled back.
        baseline = corner_areas(positions)
        floor = np.minimum(baseline * 0.05, baseline)
        for attempt in range(14):
            bad = np.any(corner_areas(trial) < floor, axis=1) | (
                aspect(trial) > aspect_limit
            )
            if not bad.any():
                positions[:] = trial
                return
            affected = np.unique(cells[bad])
            if attempt >= 6:
                trial[affected] = positions[affected]
            else:
                for i in affected:
                    if np.array_equal(trial[i], positions[i]):
                        continue
                    hit = tree.find_nearest((trial[i] + positions[i]) * 0.5)[0]
                    trial[i] = hit if hit is not None else positions[i]

    moving = []
    for i, arcs in graph.items():
        if len(arcs) == 2 and arcs[0][1] == arcs[1][1] and not fixed[i]:
            moving.append((i, arcs[0][0], arcs[1][0]))
    if moving and fair_guides:
        center, left, right = np.asarray(moving).T
        radius = (
            0.75
            * (
                np.linalg.norm(rest[left] - rest[center], axis=1)
                + np.linalg.norm(rest[right] - rest[center], axis=1)
            )
            / 2
        )
        for _ in range(8):
            goal = positions[center] * 0.5 + (positions[left] + positions[right]) * 0.25
            offset = goal - rest[center]
            goal = (
                rest[center]
                + offset
                * np.minimum(
                    1, radius / np.maximum(1e-30, np.linalg.norm(offset, axis=1))
                )[:, None]
            )
            delta = np.zeros_like(positions)
            delta[center] = goal - positions[center]
            projected_step(delta)
    fixed[list(graph)] = True
    # Existing concave corners cannot be fixed by adding subdivisions. Move
    # the reflex vertex across its neighbors' chord where the guides permit it.
    for _ in range(3):
        bad_faces, bad_corners = np.where(corner_areas(positions) <= 0)
        if not len(bad_faces):
            break
        delta = np.zeros_like(positions)
        for face, corner in zip(bad_faces, bad_corners):
            ring = cells[face]
            vertex = ring[corner]
            if fixed[vertex]:
                continue
            middle = (
                positions[ring[(corner - 1) % 4]] + positions[ring[(corner + 1) % 4]]
            ) * 0.5
            delta[vertex] = (
                middle
                + 0.15 * (middle - positions[ring[(corner + 2) % 4]])
                - positions[vertex]
            )
        projected_step(delta)

    if fixed.all():
        mesh.vertices.foreach_set(
            "co", np.ascontiguousarray(positions, dtype=np.float32).ravel()
        )
        mesh.update()
        if target is not None and target < len(cells):
            raise ValueError("All vertices are constrained at this quad target.")
        return fixed

    def unit(x):
        return x / np.maximum(1e-30, np.linalg.norm(x, axis=1))[:, None]

    quads = positions[cells]
    u = unit(quads[:, 1] - quads[:, 0])
    v = unit(np.cross(normals, u))
    u = np.cross(v, normals)

    def direction(vec, faces):
        return np.arctan2(
            np.sum(vec * v[faces], axis=1), np.sum(vec * u[faces], axis=1)
        )

    def quad_axes(q):
        return (q[:, 1] - q[:, 0] + q[:, 2] - q[:, 3]) * 0.5, (
            q[:, 3] - q[:, 0] + q[:, 2] - q[:, 1]
        ) * 0.5

    dx, dy = quad_axes(quads)
    angles = direction(dx + np.cross(dy, normals), np.arange(len(cells)))
    anchors = np.zeros(len(cells), dtype=complex)
    if constrained:
        faces, a, b = np.asarray(constrained).T
        tangents = positions[b] - positions[a]
        np.add.at(
            anchors,
            faces,
            np.linalg.norm(tangents, axis=1) * np.exp(4j * direction(tangents, faces)),
        )
    pinned = np.abs(anchors) > 1e-14
    angles[pinned] += (np.angle(anchors[pinned]) / 4 - angles[pinned] + np.pi / 4) % (
        np.pi / 2
    ) - np.pi / 4
    pairs = np.asarray(neighbors, dtype=np.int32).reshape(-1, 2)
    links = np.asarray(links, dtype=np.int32).reshape(-1, 2)
    tangents = positions[links[:, 1]] - positions[links[:, 0]]
    transport = direction(tangents, pairs[:, 0]) - direction(tangents, pairs[:, 1])
    if native_field_solver(engine)(
        len(cells), len(pairs), pairs, transport, pinned.astype(np.uint8), angles
    ):
        raise ValueError("Could not fit quad directions along the painted surface.")
    visits = np.bincount(cells.ravel(), minlength=len(rest)).clip(min=1)
    field_x = np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * v
    field_y = np.cross(normals, field_x)
    # Resolve the quarter-turn ambiguity against each quad's ordered corners.
    # Keep the fitted field in a fixed branch during positional relaxation.
    angle = direction(dx + np.cross(dy, normals), np.arange(len(cells)))
    branch = np.rint((angle - angles) / (np.pi / 2)).astype(int) % 4
    axes = (field_x, field_y, -field_x, -field_y)
    grid_x = np.choose(branch[:, None], axes)
    grid_y = np.cross(normals, grid_x)
    size = (np.linalg.norm(dx, axis=1) + np.linalg.norm(dy, axis=1)) / 2
    if adaptive > 0:
        factors = curvature_spacing(
            tree, quads.mean(axis=1), 2 * np.median(size), adaptive
        )
        face_labels = np.asarray(labels)
        for label in face_counts:
            patch = face_labels == label
            local = factors[patch]
            size[patch] *= local / np.sqrt(np.mean(local**2))
    sx = np.array([-1, 1, 1, -1])
    sy = np.array([-1, -1, 1, 1])
    offsets = (
        (
            sx[None, :, None] * grid_x[:, None, :]
            + sy[None, :, None] * grid_y[:, None, :]
        )
        * size[:, None, None]
        / 2
    )
    for _ in range(12):
        targets = positions[cells].mean(axis=1)[:, None, :] + offsets
        accum = np.zeros_like(rest)
        np.add.at(accum, cells.ravel(), targets.reshape(-1, 3))
        delta = 0.4 * (accum / visits[:, None] - positions)
        delta[fixed] = 0
        projected_step(delta)
    mesh.vertices.foreach_set(
        "co", np.ascontiguousarray(positions, dtype=np.float32).ravel()
    )
    mesh.update()
    if target is not None and target < len(cells):
        coarsen_regions(mesh, fixed, tree, target)
        if not options.adapt_count and len(mesh.polygons) != target:
            raise ValueError(
                f"Protected edges allow {len(mesh.polygons)} quads at this target."
            )
        fit_regions(source, mesh, options, engine, fair_guides=False)


def coarsen_regions(mesh, locked_indices, surface, target):
    """Collapse independent quad diagonals while retaining all feature-edge chains."""
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        fixed = {v for v in bm.verts if locked_indices[v.index]}
        crease = bm.edges.layers.float.get("crease_edge")
        guide = bm.edges.layers.bool.get(GUIDE)
        markings = [
            (
                tuple(e.verts),
                e.seam,
                e.smooth,
                e[crease] if crease else 0.0,
                e[guide] if guide else False,
            )
            for e in bm.edges
            if e.seam or not e.smooth or (crease and e[crease]) or (guide and e[guide])
        ]
        while len(bm.faces) > target:
            degree = {v: len(v.link_edges) for v in bm.verts}
            candidates = []
            for face in bm.faces:
                ring = list(face.verts)
                for k in (0, 1):
                    a, b = ring[k], ring[k + 2]
                    if a in fixed and b in fixed:
                        continue
                    if min(degree[ring[k + 1]], degree[ring[(k + 3) % 4]]) <= 3:
                        continue
                    if b in fixed:
                        a, b = b, a
                    # Favor short diagonals and avoid high-valence poles.
                    cost = (a.co - b.co).length_squared * (
                        1 + abs(degree[a] + degree[b] - 8)
                    )
                    candidates.append((cost, face, a, b))
            candidates.sort(key=lambda item: item[0])
            used = set()
            merges = {}
            for _, face, keep, drop in candidates:
                if keep in used or drop in used:
                    continue
                fan = set(keep.link_faces) | set(drop.link_faces)
                neighborhood = {v for f in fan for v in f.verts}
                if neighborhood & used:
                    continue
                common = {e.other_vert(keep) for e in keep.link_edges} & {
                    e.other_vert(drop) for e in drop.link_edges
                }
                if (
                    len(common) != 2
                    or len(set(keep.link_faces) & set(drop.link_faces)) != 1
                ):
                    continue
                point = (
                    keep.co.copy()
                    if keep in fixed
                    else surface.find_nearest((keep.co + drop.co) * 0.5)[0]
                )
                if point is None:
                    continue
                for f in fan - {face}:
                    coords = [point if v in (keep, drop) else v.co for v in f.verts]
                    sides = [coords[(i + 1) % 4] - p for i, p in enumerate(coords)]
                    normal = (coords[2] - coords[0]).cross(coords[3] - coords[1])
                    if normal.dot(f.normal) <= 0 or any(
                        sides[i - 1].cross(side).dot(normal) <= 0
                        for i, side in enumerate(sides)
                    ):
                        break
                    lengths = [edge.length_squared for edge in sides]
                    if min(lengths) * 25 < max(lengths):
                        break
                else:
                    keep.co = point
                    merges[drop] = keep
                    used.update(neighborhood)
                    if len(bm.faces) - len(merges) == target:
                        break
            if not merges:
                break
            count = len(bm.faces)
            bmesh.ops.weld_verts(bm, targetmap=merges)
            bm.normal_update()
            if len(bm.faces) != count - len(merges) or any(
                len(f.verts) != 4 for f in bm.faces
            ):
                raise ValueError(
                    "A diagonal collapse would change the quad surface topology."
                )
        for endpoints, seam, smooth, weight, marked in markings:
            edge = bm.edges.get(endpoints)
            if edge is None:
                raise ValueError("The reduction would remove a marked edge.")
            edge.seam, edge.smooth = seam, smooth
            if crease:
                edge[crease] = weight
            if guide:
                edge[guide] = marked
        bm.to_mesh(mesh)
        mesh.update()
    finally:
        bm.free()

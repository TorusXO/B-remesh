"""Create a dense quad grid on a topology-preserving triangle approximation."""

import numpy as np
from mathutils import Vector


def unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-30)


def extend_outline_tangents(
    influence, transport, left, right, cosine, outlines, centers, radius
):
    """Extend the contour cross over smooth triangle neighbors in surface units."""
    guide = influence / np.maximum(1, np.abs(influence))
    reached = np.abs(guide) > 1e-5
    smooth = ~outlines & (cosine > 0.90)
    l, r = left[smooth], right[smooth]
    dest, src = np.r_[l, r], np.r_[r, l]
    rotation = np.r_[transport[smooth], np.conj(transport[smooth])]
    decay = np.exp(
        -np.linalg.norm(centers[dest] - centers[src], axis=1) / max(radius, 1e-15)
    )
    front = reached.copy()
    for _ in range(8):
        incoming = front[src] & ~reached[dest]
        if not incoming.any():
            break
        faces = dest[incoming]
        np.add.at(
            guide, faces, guide[src[incoming]] * rotation[incoming] * decay[incoming]
        )
        count = np.bincount(faces, minlength=len(guide))
        front = count > 0
        guide[front] /= count[front]
        reached |= front
    return guide


def pair_score(xyz, tri, left, right, shared, contour_source, protected):
    """Estimate a smoothed curvature cross on triangle tangent planes."""
    p = xyz[tri]
    u = unit(p[:, 1] - p[:, 0])
    normal = unit(np.cross(u, p[:, 2] - p[:, 0]))
    v = np.cross(normal, u)
    edge = xyz[shared[:, 1]] - xyz[shared[:, 0]]
    t = unit(edge)
    nl, nr = normal[left], normal[right]
    cosine = (nl * nr).sum(axis=1)
    bend = np.linalg.norm(edge, axis=1) * np.arctan2(
        (t * np.cross(nl, nr)).sum(axis=1), cosine
    )

    def angle(faces):
        return np.arctan2((t * v[faces]).sum(axis=1), (t * u[faces]).sum(axis=1))

    al, ar = angle(left), angle(right)
    tensor = np.zeros(len(tri), np.complex128)
    np.add.at(tensor, left, bend * np.exp(2j * al))
    np.add.at(tensor, right, bend * np.exp(2j * ar))
    anchor = tensor * tensor / np.maximum(np.abs(tensor), 1e-20)
    norm = np.maximum(np.abs(anchor), np.median(np.linalg.norm(edge, axis=1)) * 0.01)
    anchor /= norm
    outlines = np.zeros(len(shared), bool)
    if contour_source is not None:
        from .contours import trace_bends

        outlines = trace_bends(xyz, tri, shared, left, right, normal, *contour_source)
    field = anchor.copy()
    transport = np.exp(4j * (al - ar))
    influence = np.zeros_like(field)
    guides = outlines | protected
    for faces, angle in ((left, al), (right, ar)):
        np.add.at(influence, faces[guides], np.exp(4j * angle[guides]))
    if guides.any() and contour_source is not None:
        _, to_source, spacing, _ = contour_source
        radius = 6 * spacing / np.linalg.norm(np.asarray(to_source)[:3, 0])
        influence += 0.55 * extend_outline_tangents(
            influence, transport, left, right, cosine, guides, p.mean(axis=1), radius
        )
    # Keep the rail tangent as a strong orientation condition during transport.
    for _ in range(12 if guides.any() else 8):
        accum = 2 * anchor + field + 8 * influence
        np.add.at(accum, left, transport * field[right])
        np.add.at(accum, right, np.conj(transport) * field[left])
        field = accum / np.maximum(1.0, np.abs(accum))
    # Removing a diagonal at 45 degrees to the cross leaves aligned quad sides.
    align = -0.5 * (
        (np.exp(-4j * al) * field[left]).real + (np.exp(-4j * ar) * field[right]).real
    )
    return align, cosine, outlines


def space_long_triangles(xyz, tri):
    """Bisect long proxy triangles on both sides of each selected edge."""
    p = xyz[tri]
    area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    pitch = np.sqrt(area.mean() * 2 / np.sqrt(3))
    allowance = len(tri) // 5
    original = len(tri)
    for _ in range(5):
        end = np.roll(tri, -1, axis=1)
        length = np.linalg.norm(xyz[end] - xyz[tri], axis=2)
        longest = length.argmax(axis=1)
        size = length.max(axis=1)
        active = (size > 2.1 * pitch) & (size > 2.5 * length.min(axis=1))
        active_ids = np.flatnonzero(active)
        if not len(active_ids) or allowance <= 0:
            break
        keys = (np.minimum(tri, end).astype(np.uint64) << 32) | np.maximum(
            tri, end
        ).astype(np.uint64)
        # Only mutually longest edges are cut, so each triangle splits at most once.
        proposed = np.unique(keys[active_ids, longest[active]])
        marked = np.isin(keys, proposed)
        conflict = marked & (np.arange(3) != longest[:, None])
        proposed = np.setdiff1d(proposed, keys[conflict])
        if not len(proposed):
            break
        a, b = proposed >> 32, proposed & 0xFFFFFFFF
        priority = np.argsort(-np.linalg.norm(xyz[a] - xyz[b], axis=1), kind="stable")
        selected = np.sort(proposed[priority[: max(1, allowance // 2)]])
        rows, side = np.nonzero(np.isin(keys, selected))
        mid = len(xyz) + np.searchsorted(selected, keys[rows, side])
        a, b, c = tri[rows, side], tri[rows, (side + 1) % 3], tri[rows, (side + 2) % 3]
        xyz = np.vstack((xyz, 0.5 * (xyz[selected >> 32] + xyz[selected & 0xFFFFFFFF])))
        keep = np.ones(len(tri), bool)
        keep[rows] = False
        tri = np.vstack(
            (tri[keep], np.column_stack((a, mid, c)), np.column_stack((mid, b, c)))
        ).astype(np.int32)
        allowance -= len(rows)
    if len(tri) != original:
        print(
            f"B-remesh subdivided long proxy edges, adding {len(tri) - original:,} triangles",
            flush=True,
        )
    return xyz, tri


def extend_panel_pairs(chosen, order, used, left, right, score, normal_cosine, limit):
    """Replace one pair between two unmatched triangles with two smooth quads."""
    if len(chosen) >= limit:
        return chosen
    # Each loose triangle otherwise introduces a three-way junction when the
    # cage is subdivided. Use only admissible edges from the original matching.
    loose = np.full(len(used), -1, dtype=np.intp)
    candidates = order[(normal_cosine[order] > 0.98) & (score[order] > 0.25)]
    for a, b in ((left, right), (right, left)):
        ids = candidates[~used[a[candidates]] & used[b[candidates]]]
        # Pick the highest-scoring loose neighbor across either winding.
        _, first = np.unique(b[ids], return_index=True)
        ids = ids[first]
        other = loose[b[ids]]
        win = (other < 0) | (score[ids] > score[other])
        loose[b[ids[win]]] = ids[win]
    selected = np.asarray(chosen, dtype=np.intp)
    a, b = loose[left[selected]], loose[right[selected]]
    ok = (a >= 0) & (b >= 0) & (normal_cosine[selected] > 0.98)
    # Do not exchange an excellent quad for two slivers to eliminate poles.
    gain = np.minimum(score[a], score[b]) - 0.40 * score[selected]
    options = np.flatnonzero(ok & (gain > 0))
    keep = np.ones(len(chosen), bool)
    added = []
    for j in options[np.argsort(-gain[options], kind="stable")]:
        if len(chosen) + len(added) // 2 >= limit:
            break
        e, g = a[j], b[j]
        x = left[e] if not used[left[e]] else right[e]
        y = left[g] if not used[left[g]] else right[g]
        if x != y and not (used[x] or used[y]):
            used[x] = used[y] = True
            keep[j] = False
            added.extend((e, g))
    return selected[keep].tolist() + added


def retriangulate_flat_slivers(xyz, tri, protected, panel_parents=None):
    """Split the neighboring triangle at a collinear midpoint, keeping marked sides."""
    from .planner import edge_keys

    p = xyz[tri]
    sides = np.roll(p, -1, axis=1) - p
    lengths = (sides * sides).sum(axis=2)
    longest = lengths.argmax(axis=1)
    span2 = lengths.max(axis=1)
    twice_area = np.linalg.norm(np.cross(sides[:, 0], sides[:, 1]), axis=1)
    # Source positions pass through a float32 normalization before pairing.
    # Bound any change by both coordinate roundoff and the local edge length.
    roundoff = 4 * np.finfo(np.float32).eps * np.abs(p).max(axis=(1, 2))
    flat = np.flatnonzero((span2 > 0) & (twice_area <= np.minimum(
        roundoff * np.sqrt(span2), 1e-4 * span2
    )))
    if not len(flat):
        return xyz, tri, panel_parents
    keys = edge_keys(tri, np.roll(tri, -1, axis=1)).ravel()
    order = np.argsort(keys)
    sorted_keys = keys[order]
    locked = set(edge_keys(*protected.T))
    used_faces, inserted = set(), set()
    points, extra_faces, extra_parents = [], [], []
    tri = tri.copy()
    for face in flat:
        side = longest[face]
        key = keys[3 * face + side]
        if face in used_faces or key in locked:
            continue
        start, end = sorted_keys.searchsorted(key), sorted_keys.searchsorted(key, side="right")
        if end - start != 2:
            continue
        first, second = order[start:end]
        other, k = divmod(second if first // 3 == face else first, 3)
        if other in used_faces:
            continue
        a, b, tip = np.roll(tri[other], -k)
        mid = tri[face, (side + 2) % 3]
        if tri[face, side] != b or tri[face, (side + 1) % 3] != a or mid == tip:
            continue
        diagonal = edge_keys(mid, tip)
        i = sorted_keys.searchsorted(diagonal)
        normal = np.cross(xyz[b] - xyz[a], xyz[tip] - xyz[a])
        n1 = np.cross(xyz[mid] - xyz[a], xyz[tip] - xyz[a])
        n2 = np.cross(xyz[b] - xyz[mid], xyz[tip] - xyz[mid])
        if min(n1 @ normal, n2 @ normal) <= 0:
            continue
        if diagonal in inserted or (i < len(keys) and sorted_keys[i] == diagonal):
            # The opposite vertices may already share an edge elsewhere on the
            # shell. Route the new diagonal through a private interior vertex
            # so that the existing edge keeps exactly its original face fan.
            center = len(xyz) + len(points)
            points.append((xyz[mid] + xyz[tip]) * .5)
            tri[face], tri[other] = (a, mid, center), (mid, b, center)
            extra_faces.extend(((tip, a, center), (b, tip, center)))
            if panel_parents is not None:
                extra_parents.extend((panel_parents[face], panel_parents[other]))
        else:
            tri[face], tri[other] = (a, mid, tip), (mid, b, tip)
            inserted.add(diagonal)
        used_faces.update((face, other))
    if points:
        xyz = np.vstack((xyz, points))
        tri = np.vstack((tri, np.asarray(extra_faces, dtype=tri.dtype)))
        if panel_parents is not None:
            panel_parents = np.concatenate((panel_parents, extra_parents))
    return xyz, tri, panel_parents


def build(proxy, target, contour_source=None, *, split_long=True, region_rows=False,
          painted=None, panel_parents=None, preferred_diagonals=None):
    from .surface import indexed_mesh, mesh_values, SHELL_ANCHOR

    xyz = mesh_values(proxy.vertices, "co", np.float32, 3).astype(np.float64)
    tri = mesh_values(proxy.loops, "vertex_index", np.int32).reshape(-1, 3)
    from . import marked
    from .planner import edge_keys
    protected, parents = marked.marked_edges(proxy)
    if len(protected) or region_rows:
        xyz, tri, panel_parents = retriangulate_flat_slivers(xyz, tri, protected, panel_parents)
    before_spacing = len(tri)
    if contour_source is not None and split_long and not len(protected):
        xyz, tri = space_long_triangles(xyz, tri)
    tail = np.roll(tri, -1, axis=1)
    keys = (np.minimum(tri, tail).astype(np.uint64) << 32) | np.maximum(
        tri, tail
    ).astype(np.uint64)
    ordered = np.argsort(keys.ravel(), kind="stable")
    parallel = keys.ravel()[ordered]
    paired = np.flatnonzero(parallel[:-1] == parallel[1:])
    a, b = ordered[paired], ordered[paired + 1]
    left, right = a // 3, b // 3
    ka, kb = a % 3, b % 3
    shared = np.column_stack((tri[left, ka], tri[left, (ka + 1) % 3]))
    rings = np.column_stack(
        (shared[:, 1], tri[left, (ka + 2) % 3], shared[:, 0], tri[right, (kb + 2) % 3])
    )
    fixed_edges = np.isin(edge_keys(*shared.T), edge_keys(*protected.T))
    guides = fixed_edges & region_rows
    if painted is not None:
        tree, to_source, labels = painted
        centers = xyz[tri].mean(axis=1)
        patch = labels[[tree.find_nearest(to_source @ Vector(p))[2] for p in centers]]
        guides |= patch[left] != patch[right]
    align, cosine, outlines = pair_score(xyz, tri, left, right, shared, contour_source, guides)
    edges = np.roll(xyz[rings], -1, axis=1) - xyz[rings]
    turns = np.cross(np.roll(edges, 1, axis=1), edges)
    sine = (turns * unit(turns.sum(axis=1))[:, None, :]).sum(axis=2)
    length = np.linalg.norm(edges, axis=2)
    shape = (sine / np.maximum(length * np.roll(length, 1, axis=1), 1e-30)).min(axis=1)
    score = shape * np.sqrt(length.min(axis=1) / np.maximum(length.max(axis=1), 1e-30))
    score *= 1 + (0.65 if outlines.any() or guides.any() else 0.30) * align
    order = np.argsort(-score, kind="stable")
    order = order[~fixed_edges[order]]
    order = order[(shape[order] > 0.12) & (cosine[order] > 0.65) & ~outlines[order]]
    used = np.zeros(len(tri), dtype=bool)
    planned = None
    outline_edges = shared[outlines]
    fine_faces = 3 * len(tri)
    if contour_source is not None and outlines.any() and not len(protected):
        from .panels import plan_panels

        _, to_source, spacing, _ = contour_source
        pitch = spacing / np.linalg.norm(np.asarray(to_source)[:3, 0])
        planned = plan_panels(xyz, tri, outline_edges, pitch)
        if planned is not None:
            used, added, panel_triangles, panel_quads, panel_edges, mids, tc, qc = planned
            order = order[~(used[left[order]] | used[right[order]])]
            fine_faces += 3 * (len(panel_triangles) - used.sum()) + 4 * len(panel_quads)
    limit = max(0, round((fine_faces - target) / 2))
    chosen = []
    if preferred_diagonals is not None:
        # Pair the planned ribbon first. Spend remaining pairs on transverse
        # spokes whose removal brings a rim vertex closer to regular valence.
        distinct, uses = np.unique(keys, return_counts=True)
        boundary = distinct[uses == 1]
        on_cut = np.zeros(len(xyz), bool)
        on_cut[(boundary >> 32).astype(np.intp)] = True
        on_cut[(boundary & 0xFFFFFFFF).astype(np.intp)] = True
        degree = np.bincount(
            np.r_[distinct >> 32, distinct & 0xFFFFFFFF].astype(np.intp),
            minlength=len(xyz),
        )
        first = order[np.isin(edge_keys(*shared[order].T), preferred_diagonals)]
        touches_cut = on_cut[shared].any(axis=1)
        spokes = order[on_cut[shared[order]].sum(axis=1) == 1]
        rim_vertex = np.where(
            on_cut[shared[spokes, 0]], shared[spokes, 0], shared[spokes, 1]
        )
        spokes = spokes[np.argsort(-degree[rim_vertex], kind="stable")]
        for i in np.r_[first, spokes]:
            a, b = shared[i]
            if (
                len(chosen) < limit
                and not used[left[i]]
                and not used[right[i]]
                and degree[a] > 3
                and degree[b] > 3
            ):
                used[left[i]] = used[right[i]] = True
                degree[shared[i]] -= 1
                chosen.append(i)
    for i in order:
        if len(chosen) >= limit:
            break
        f, g = left[i], right[i]
        if not (used[f] or used[g]):
            if preferred_diagonals is not None and touches_cut[i]:
                ends = shared[i]
                if np.any(on_cut[ends] & (degree[ends] <= 3)):
                    continue
                degree[ends] -= 1
            used[f] = used[g] = True
            chosen.append(i)
    if outlines.any() and not len(protected):
        chosen = extend_panel_pairs(chosen, order, used, left, right, score, cosine, limit)
    groups = (tri[~used], rings[np.array(chosen, dtype=int)])
    if planned is not None:
        groups = (np.vstack((groups[0], panel_triangles)), np.vstack((groups[1], panel_quads)))
        retained = np.unique(np.concatenate([faces.ravel() for faces in groups]))
        xyz = np.vstack((xyz, added))[retained]
        groups = tuple(np.searchsorted(retained, faces) for faces in groups)
        outline_edges = np.searchsorted(retained, outline_edges)
        panel_edges = np.searchsorted(retained, panel_edges)
    # Every coarse edge receives exactly one shared midpoint. This also
    # stitches triangle-to-quad transitions without hanging vertices.
    keys = []
    for faces in groups:
        other = np.roll(faces, -1, axis=1)
        keys.append(
            (
                (np.minimum(faces, other).astype(np.uint64) << 32)
                | np.maximum(faces, other).astype(np.uint64)
            ).ravel()
        )
    distinct, indices = np.unique(np.concatenate(keys), return_inverse=True)
    edge_centers = (xyz[distinct >> 32] + xyz[distinct & 0xFFFFFFFF]) * 0.5
    if planned is not None:
        from .planner import edge_keys
        edge_centers[np.searchsorted(distinct,edge_keys(*panel_edges.T))] = mids
    points = [xyz, edge_centers]
    cells = []
    offset = 0
    start = len(xyz) + len(edge_centers)
    for group_index, faces in enumerate(groups):
        mid = indices[offset : offset + faces.size].reshape(faces.shape) + len(xyz)
        center = np.broadcast_to(
            np.arange(start, start + len(faces))[:, None], faces.shape
        )
        cells.append(
            np.stack((faces, mid, center, np.roll(mid, 1, axis=1)), axis=2).reshape(
                -1, 4
            )
        )
        face_centers = xyz[faces].mean(axis=1)
        if planned is not None:
            fitted = (tc,qc)[group_index]
            if len(fitted):
                face_centers[-len(fitted):] = fitted
        points.append(face_centers)
        offset += faces.size
        start += len(faces)
    points, cells = np.concatenate(points), np.concatenate(cells)
    mesh = indexed_mesh("Dense field-aligned quads", points, cells)
    if panel_parents is not None:
        # Protected borders prevent pairing across panels. All children of a
        # pair therefore inherit the same panel as its first triangle.
        face_parents = np.r_[np.repeat(panel_parents[~used], 3),
                             np.repeat(panel_parents[left[np.asarray(chosen, dtype=int)]], 4)]
        mesh.attributes.new(".b_remesh_panel_parent", "INT", "FACE").data.foreach_set(
            "value", face_parents)
    anchors = proxy.attributes.get(SHELL_ANCHOR)
    if anchors is not None:
        # Old vertices seed each connected output shell. New panel interiors,
        # split edges and face centers take the label of that same shell.
        labels = mesh_values(anchors.data, "value", np.int32)
        original = (
            retained[retained < len(labels)]
            if planned is not None
            else np.arange(len(labels))
        )
        seeds = np.zeros(len(points), np.int32)
        seeds[: len(original)] = labels[original]
        mesh.attributes.new(SHELL_ANCHOR, "INT", "POINT").data.foreach_set(
            "value", seeds
        )
    if len(protected):
        mid = len(xyz) + np.searchsorted(distinct, edge_keys(*protected.T))
        children = np.vstack((np.column_stack((protected[:,0],mid)),np.column_stack((mid,protected[:,1]))))
        marked.write_labels(mesh,children,np.tile(parents,2))
    if len(tri) > before_spacing:
        mesh["b_remesh_split_long_edges"] = True
    if outlines.any():
        from .planner import edge_keys

        rails = outline_edges
        mid = len(xyz) + np.searchsorted(distinct, edge_keys(*rails.T))
        keys = np.r_[edge_keys(rails[:, 0], mid), edge_keys(rails[:, 1], mid)]
        pairs = mesh_values(mesh.edges, "vertices", np.int32, 2)
        attr = mesh.attributes.new(".b_remesh_outline", "BOOLEAN", "EDGE")
        attr.data.foreach_set("value", np.isin(edge_keys(*pairs.T), keys))
    return mesh


def subdivide(mesh):
    from .surface import indexed_mesh, mesh_values

    points = mesh_values(mesh.vertices, "co", np.float32, 3)
    cells = mesh_values(mesh.loops, "vertex_index", np.int32).reshape(-1, 4)
    other = np.roll(cells, -1, axis=1)
    keys = (np.minimum(cells, other).astype(np.uint64) << 32) | np.maximum(
        cells, other
    ).astype(np.uint64)
    unique, ids = np.unique(keys.ravel(), return_inverse=True)
    mid = ids.reshape(cells.shape) + len(points)
    center = np.broadcast_to(
        (np.arange(len(cells)) + len(points) + len(unique))[:, None], cells.shape
    )
    points = np.concatenate(
        (
            points,
            (points[unique >> 32] + points[unique & 0xFFFFFFFF]) * 0.5,
            points[cells].mean(axis=1),
        )
    )
    cells = np.stack((cells, mid, center, np.roll(mid, 1, axis=1)), axis=2).reshape(
        -1, 4
    )
    return indexed_mesh("Dense quad refinement", points, cells)


def relax_grid(mesh, source_hit, hard_edges):
    """Even out long, narrow cells while staying on the same sampled sheet."""
    from .surface import mesh_values

    xyz = mesh_values(mesh.vertices, "co", np.float32, 3).astype(np.float64)
    cells = mesh_values(mesh.loops, "vertex_index", np.int32).reshape(-1, 4)
    a, b = mesh_values(mesh.edges, "vertices", np.int32, 2).T
    owner = mesh_values(mesh.loops, "edge_index", np.int32).reshape(-1, 4)
    uses = np.bincount(owner.ravel(), minlength=len(a))
    pinned = np.zeros(len(xyz), dtype=bool)
    pinned[a[uses != 2]] = pinned[b[uses != 2]] = True
    degree = np.maximum(
        1, np.bincount(a, minlength=len(xyz)) + np.bincount(b, minlength=len(xyz))
    )
    if hard_edges:
        fn = mesh_values(mesh.polygons, "normal", np.float32, 3)
        normal_sum = np.stack(
            [
                np.bincount(owner.ravel(), np.repeat(fn[:, j], 4), len(a))
                for j in range(3)
            ],
            axis=1,
        )
        sharp = (uses == 2) & (
            np.linalg.norm(normal_sum, axis=1) < 2 * np.cos(np.deg2rad(25))
        )
        pinned[a[sharp]] = pinned[b[sharp]] = True

    def corner_turns(points):
        sides = np.roll(points, -1, axis=1) - points
        return np.cross(np.roll(sides, 1, axis=1), sides)

    for _ in range(4):
        centers = (
            np.stack(
                [
                    np.bincount(a, xyz[b, j], len(xyz))
                    + np.bincount(b, xyz[a, j], len(xyz))
                    for j in range(3)
                ],
                axis=1,
            )
            / degree[:, None]
        )
        trial = xyz.copy()
        active = np.flatnonzero(~pinned)
        for i in active:
            point = xyz[i] + 0.55 * (centers[i] - xyz[i])
            hit = source_hit(point, i)
            if (
                hit[0] is not None
                and (np.asarray(hit[0]) - point).dot(np.asarray(hit[0]) - point)
                <= (1.5 * np.linalg.norm(point - xyz[i]) + 1e-7) ** 2
            ):
                trial[i] = hit[0]
        ref = corner_turns(xyz[cells]).sum(axis=1)
        for _ in range(16):
            turns = corner_turns(trial[cells])
            invalid = (np.sum(turns * ref[:, None], axis=2) <= 0).any(axis=1)
            invalid |= (
                np.sum(turns * turns.sum(axis=1, keepdims=True), axis=2) <= 0
            ).any(axis=1)
            invalid &= (trial[cells] != xyz[cells]).any(axis=(1, 2))
            if not invalid.any():
                break
            trial[cells[invalid]] = xyz[cells[invalid]]
        else:
            break
        xyz = trial
    mesh.vertices.foreach_set("co", xyz.astype(np.float32).ravel())
    mesh.update()

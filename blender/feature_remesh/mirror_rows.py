"""Rebuild the first row of triangles along a mirror cut as paired quads."""

import itertools

import bpy
import numpy as np

from . import marked, planner, surface


def strip_candidate(xyz, outer, inner, pitch, normals):
    """Match the samples of the cut to the inboard edge chain on a smooth strip."""
    p, q = xyz[outer].astype(float), xyz[inner].astype(float)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    lengths = np.linalg.norm(np.diff(q, axis=0), axis=1)
    if arc[-1] <= 0 or lengths.min() <= 0:
        return None
    samples = np.r_[0.0, np.cumsum(lengths)] * (arc[-1] / lengths.sum())
    rail = np.column_stack([np.interp(samples, arc, p[:, i]) for i in range(3)])
    # The source profile must still lie on the new piecewise linear cut.
    approx = np.column_stack([np.interp(arc, samples, rail[:, i]) for i in range(3)])
    if np.max(np.linalg.norm(p - approx, axis=1)) > 0.12 * pitch:
        return None
    quads = np.stack((rail[:-1], rail[1:], q[1:], q[:-1]), axis=1)
    edges = np.roll(quads, -1, axis=1) - quads
    unit = planner.unit(edges)
    normal = planner.unit(normals.sum(axis=0))
    turns = np.cross(np.roll(unit, 1, axis=1), unit)
    sine = (turns @ normal).min()
    if sine < 0.22 or (normals @ normal).min() < 0.94:
        return None
    size = np.linalg.norm(edges, axis=2)
    ratio = (size.min(axis=1) / size.max(axis=1)).min()
    if ratio < 0.10:
        return None
    return rail[1:-1], sine * np.sqrt(ratio)


def rebuild_strip(proxy, parents, pitch, signature):
    from .panel_curves import mirror_anchors, rim_edges, simplify_rim

    xyz = surface.mesh_values(proxy.vertices, "co", np.float32, 3)
    tri = surface.mesh_values(proxy.loops, "vertex_index", np.int32).reshape(-1, 3)
    boundary = rim_edges(proxy)
    if not len(boundary):
        return None
    locked_edges, labels = marked.marked_edges(proxy)
    contacts = np.intersect1d(boundary, locked_edges)
    anchors = mirror_anchors(xyz, boundary, contacts, pitch)
    tri, kept, survivors = simplify_rim(xyz, tri, boundary, anchors)
    reduced = len(kept) != len(parents)
    parents = parents[kept]
    boundary = survivors[boundary]
    boundary = boundary[boundary[:, 0] != boundary[:, 1]]
    rim = np.zeros(len(xyz), bool)
    rim[boundary] = True
    locked = {tuple(sorted(pair)) for pair in locked_edges}
    protected = np.zeros(len(xyz), bool)
    protected[locked_edges] = True
    boundary_edges = {tuple(sorted(pair)) for pair in boundary}
    counts = rim[tri].sum(axis=1)
    outgoing = {}
    # Each triangle in the band goes from one transverse edge to the next,
    # advancing either along the cut or along the opposite edge of the band.
    for f in np.flatnonzero((counts == 1) | (counts == 2)):
        face = tri[f]
        outer_base = counts[f] == 2
        k = np.flatnonzero(rim[face] != outer_base)[0]
        tip, a, b = face[k], face[(k + 1) % 3], face[(k + 2) % 3]
        if outer_base:
            base = tuple(sorted((a, b)))
            if base not in boundary_edges or base in locked:
                continue
            start, end = (a, tip), (b, tip)
        else:
            start, end = (tip, b), (tip, a)
        outgoing[start] = (end, f)

    degree = np.bincount(tri.ravel(), minlength=len(xyz))
    normals = planner.unit(
        np.cross(xyz[tri[:, 1]] - xyz[tri[:, 0]], xyz[tri[:, 2]] - xyz[tri[:, 0]])
    )
    candidates = []
    for start in outgoing:
        outer, inner = [start[0]], [start[1]]
        spoke = start
        faces = []
        for _ in range(12):
            step = outgoing.get(spoke)
            if step is None or (faces and tuple(sorted(spoke)) in locked):
                break
            end, f = step
            if end[0] != spoke[0]:
                if end[0] in outer or (len(outer) > 1 and protected[outer[-1]]):
                    break
                outer.append(end[0])
            else:
                if end[1] in inner or len(inner) >= 6:
                    break
                inner.append(end[1])
            faces.append(f)
            spoke = end
            if len(outer) < 2 or len(inner) < 2:
                continue
            # Removing a rim vertex requires ownership of its entire half-star.
            if any(np.count_nonzero(tri[faces] == v) != degree[v] for v in outer[1:-1]):
                continue
            result = strip_candidate(xyz, outer, inner, pitch, normals[faces])
            if result is not None:
                samples, quality = result
                candidates.append(
                    (
                        quality * len(faces),
                        tuple(faces),
                        outer.copy(),
                        inner.copy(),
                        samples,
                    )
                )

    used = np.zeros(len(tri), bool)
    nearby = tri[counts > 0]
    existing_edges = set(planner.edge_keys(nearby, np.roll(nearby, -1, axis=1)).ravel())
    new_points, new_faces, new_parents, diagonals = [], [], [], []
    for _, faces, outer, inner, samples in sorted(candidates, key=lambda c: -c[0]):
        subset = list(faces)
        if used[subset].any():
            continue
        if len(inner) == 2 and len(outer) > 2:
            shortcut = planner.edge_keys(outer[0], outer[-1])
            if shortcut in existing_edges:
                continue  # Two shortcuts around a small hole would seal it.
            existing_edges.add(shortcut)
        used[subset] = True
        start = len(xyz) + len(new_points)
        rail = [outer[0], *range(start, start + len(samples)), outer[-1]]
        new_points.extend(samples)
        # Map each new triangle to the nearest old face in this same strip.
        centers = xyz[tri[subset]].mean(axis=1)
        outer_xyz = np.vstack((xyz[outer[0]], samples, xyz[outer[-1]]))
        for i, (a, b) in enumerate(itertools.pairwise(inner)):
            c, d = rail[i : i + 2]
            new_faces.extend(((c, d, b), (c, b, a)))
            diagonals.append((c, b))
            middle = [
                (outer_xyz[i] + outer_xyz[i + 1] + xyz[b]) / 3,
                (outer_xyz[i] + xyz[a] + xyz[b]) / 3,
            ]
            nearest = np.linalg.norm(
                np.asarray(middle)[:, None] - centers, axis=2
            ).argmin(axis=1)
            new_parents.extend(parents[np.asarray(subset)[nearest]])
    if not new_faces and not reduced:
        return None
    all_xyz = np.vstack((xyz, np.asarray(new_points).reshape(-1, 3)))
    used_ids, compact = np.unique(
        np.vstack((tri[~used], np.asarray(new_faces, np.int32).reshape(-1, 3))),
        return_inverse=True,
    )
    mesh = surface.indexed_mesh(
        "Mirror row cage", all_xyz[used_ids], compact.reshape(-1, 3)
    )
    try:
        try:
            valid = surface.topology(mesh) == signature
        except ValueError:
            valid = False
        if not valid:
            bpy.data.meshes.remove(mesh)
            return None
        if len(locked_edges):
            marked.write_labels(mesh, np.searchsorted(used_ids, locked_edges), labels)
        priority = planner.edge_keys(
            *np.searchsorted(used_ids, np.asarray(diagonals, np.int32).reshape(-1, 2)).T
        )
        return mesh, np.r_[parents[~used], new_parents].astype(np.int32), priority
    except Exception:
        bpy.data.meshes.remove(mesh)
        raise


def space_inboard(xyz, tri, rim, fixed, borders, parents, tracker, pitch, axis, side):
    """Distribute the inner rings over the source sheet beside the symmetry cut."""
    active = np.zeros(len(xyz), bool)
    active[rim] = True
    distance = side * xyz[:, axis]
    for _ in range(5):
        active[tri[active[tri].any(axis=1)]] = True
        active &= distance < 5 * pitch
    active &= ~fixed
    positions = np.flatnonzero(active)
    if not len(positions):
        return xyz
    # Ramp the displacement into neighboring rows so a close support vertex
    # can move out together with the mesh behind it.
    trial = xyz.copy()
    trial[positions, axis] += (
        side * 1.4 * pitch * (1 - np.clip(distance[positions] / (5 * pitch), 0, 1)) ** 2
    )
    starts = np.full(len(xyz), -1, np.int32)
    starts[tri] = parents[:, None]
    hit, _ = tracker.walk(trial[positions], starts[positions])
    trial[positions] = hit
    # Shared panel contacts slide only along their existing border.
    deg = np.bincount(borders.ravel(), minlength=len(xyz))
    moving = positions[deg[positions] == 2]
    adjacent = borders[:, ::-1].ravel()[np.argsort(borders.ravel(), kind="stable")]
    neighbors = adjacent[(np.cumsum(deg) - deg)[moving, None] + np.arange(2)]
    delta = xyz[neighbors] - xyz[moving, None]
    t = np.clip(
        np.einsum("ij,ikj->ik", trial[moving] - xyz[moving], delta)
        / np.maximum(np.sum(delta * delta, axis=2), 1e-30),
        0,
        0.55,
    )
    options = xyz[moving, None] + t[:, :, None] * delta
    best = np.linalg.norm(options - trial[moving, None], axis=2).argmin(axis=1)
    trial[moving] = options[np.arange(len(best)), best]
    junctions = (deg > 0) & (deg != 2)
    trial[junctions] = xyz[junctions]
    trial[side * trial[:, axis] < distance] = xyz[side * trial[:, axis] < distance]
    return planner.bounded_move(xyz, trial, tri, preserve_shape=True)

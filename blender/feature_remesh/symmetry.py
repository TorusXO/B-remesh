"""Construct one contour cage per mirror orbit and share its connectivity."""

from collections import Counter

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import detail, planner, progress
from .guided import values


def positive_half(proxy, axis, side=1, *, tolerance=1e-5, polygon_layer=None):
    bm = bmesh.new()
    try:
        bm.from_mesh(proxy)
        if polygon_layer is not None:
            parent = bm.faces.layers.int.get(polygon_layer) or bm.faces.layers.int.new(polygon_layer)
            for face in bm.faces:
                face[parent] = face.index
        normal = Vector((0, 0, 0))
        normal[axis] = side
        bmesh.ops.bisect_plane(
            bm,
            geom=[*bm.verts, *bm.edges, *bm.faces],
            plane_co=(0, 0, 0),
            plane_no=normal,
            dist=tolerance,
            clear_inner=True,
        )
        if not bm.faces:
            raise ValueError(
                "The selected symmetry plane has no positive-side surface."
            )
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
        mesh = bpy.data.meshes.new("Positive mirror half")
        bm.to_mesh(mesh)
        return mesh
    finally:
        bm.free()


def source_half_topology(mesh, axis, side, tolerance, library):
    """Measure the mirror of the stitched source before the proxy is decimated."""
    from .surface import indexed_topology

    half = positive_half(mesh, axis, side, tolerance=tolerance)
    try:
        signature = indexed_topology(half, library)[0]
    finally:
        bpy.data.meshes.remove(half)
    return signature, doubled_topology(signature)


def doubled_topology(signature):
    doubled = Counter()
    for (euler, boundaries), count in signature.items():
        # Gluing two copies along boundary circles doubles Euler characteristic.
        # An island entirely on this side gives two separate closed shells.
        if boundaries:
            doubled[2 * euler, 0] += count
        else:
            doubled[euler, 0] += 2 * count
    return doubled


def reflected(half, axis, spacing, marks=None, *, side=1):
    from .surface import indexed_mesh

    xyz = values(half.vertices, "co", np.float32, 3)
    cells = values(half.loops, "vertex_index", np.int32).reshape(-1, 4)
    edges, ids = planner.edge_table(cells)
    # The incoming full sculpt is closed. Only plane cuts can be boundaries.
    seam = np.zeros(len(xyz), bool)
    seam[edges[np.bincount(ids.ravel()) == 1]] = True
    if np.abs(xyz[seam, axis]).max(initial=0) > 0.35 * spacing:
        raise ValueError(
            f"The fitted mirror seam moved {np.abs(xyz[seam, axis]).max() / spacing:.2f} edge lengths from the plane."
        )
    xyz[seam, axis] = 0
    if (xyz[~seam, axis] * (marks.side if marks else side) <= 0).any():
        raise ValueError("An interior row crossed the symmetry plane.")
    sides = np.roll(xyz[cells], -1, axis=1) - xyz[cells]
    turns = np.cross(np.roll(sides, 1, axis=1), sides)
    if ((turns * turns.sum(axis=1, keepdims=True)).sum(axis=2) <= 0).any():
        raise ValueError("Fitting the mirror seam folded a quad.")
    copy = np.arange(len(xyz), dtype=np.int32)
    copy[~seam] = np.arange(len(xyz), len(xyz) + np.count_nonzero(~seam))
    other = xyz[~seam].copy()
    other[:, axis] *= -1
    result = indexed_mesh(
        "Mirrored contour grid",
        np.vstack((xyz, other)),
        np.vstack((cells, copy[cells[:, ::-1]])),
    )
    try:
        if marks is not None:
            from . import marked

            pairs, labels = marked.marked_edges(half)
            marked.write_labels(
                result,
                np.vstack((pairs, copy[pairs])),
                np.r_[labels, marks.partner[labels]],
            )
        result_edges = values(result.edges, "vertices", np.int32, 2)
        result_keys = planner.edge_keys(*result_edges.T)
        original_edges = values(half.edges, "vertices", np.int32, 2)
        for name in ("b_remesh_feature_rail", "b_remesh_contour"):
            if (attr := half.attributes.get(name)) is not None:
                rail_edges = original_edges[values(attr.data, "value", np.bool_)]
                both = np.vstack((rail_edges, copy[rail_edges]))
                result.attributes.new(name, "BOOLEAN", "EDGE").data.foreach_set(
                    "value", np.isin(result_keys, planner.edge_keys(*both.T))
                )
        return result
    except Exception:
        bpy.data.meshes.remove(result)
        raise


def fit_reflection(mesh, axis, spacing, hits, tracker, seeds, mirror_one_side):
    """Keep the reflected grid within one target edge of the required source sides."""
    from .marked import marked_edges

    distances = np.fromiter((hit[3] for hit in hits), np.float64, count=len(hits))
    if distances.max() <= spacing:
        return seeds
    xyz = values(mesh.vertices, "co", np.float32, 3)
    cells = values(mesh.loops, "vertex_index", np.int32).reshape(-1, 4)
    first, second = np.split(cells, 2)
    original = np.unique(first)
    if mirror_one_side:
        sign = "+" if xyz[original, axis].sum(dtype=np.float64) >= 0 else "−"
        mesh["b_remesh_mirror_source"] = sign + "XYZ"[axis]
        if distances[original].max() <= spacing:
            return seeds

    # The reflected faces share their winding-reversed corner indices with
    # the planning half. This also identifies welded vertices on the plane.
    partner = np.arange(len(xyz), dtype=np.int32)
    partner[first.ravel()] = second[:, ::-1].ravel()
    pinned = np.zeros(len(xyz), bool)
    pinned[marked_edges(mesh)[0]] = True
    active = distances > 0.65 * spacing
    if not mirror_one_side:
        active |= active[partner]
    # Carry neighboring rows with each correction. Keep one outer ring fixed
    # and include every face incident to a moving point in the fold checks.
    for _ in range(2):
        active[first[active[first].any(axis=1)]] = True
    verts, local = np.unique(first[active[first].any(axis=1)], return_inverse=True)
    local = local.reshape(-1, 4)
    base = xyz[verts]
    points = base.copy()
    mate = partner[verts]
    seam = mate == verts
    fixed = ~active[verts] | pinned[verts] | pinned[mate]
    reflection = np.ones(3, np.float32)
    reflection[axis] = -1
    parents, opposite = seeds[verts], seeds[mate]
    edges, _ = planner.edge_table(local)
    a, b = np.vstack((edges, edges[:, ::-1])).T
    degree = np.bincount(a)
    progress.report(0.80, "Fitting mirror pairs to the source surface")
    for attempt in range(33):
        hit, parents = tracker.walk(points, parents)
        delta = np.subtract(hit, points, dtype=np.float64)
        error = np.linalg.norm(delta, axis=1)
        if not mirror_one_side:
            other, opposite = tracker.walk(points * reflection, opposite)
            offset = np.subtract(other * reflection, points, dtype=np.float64)
            error = np.maximum(error, np.linalg.norm(offset, axis=1))
            delta = 0.5 * (delta + offset)
        if error.max() <= spacing:
            xyz[verts] = points
            xyz[mate] = points * reflection
            seeds[verts] = parents
            if mirror_one_side:
                _, opposite = tracker.walk(xyz[mate], opposite)
            seeds[mate] = opposite
            mesh.vertices.foreach_set("co", xyz.ravel())
            mesh.update()
            return seeds
        if attempt == 32:
            break
        mean = np.column_stack([np.bincount(a, delta[b, j]) / degree for j in range(3)])
        step = 0.6 * delta + 0.4 * mean
        step *= np.minimum(
            1, 0.45 * spacing / np.maximum(np.linalg.norm(step, axis=1), 1e-20)
        )[:, None]
        step[fixed] = 0
        trial = points + step.astype(np.float32)
        trial[seam, axis] = 0
        crossed = ~seam & (np.sign(trial[:, axis]) != np.sign(base[:, axis]))
        trial[crossed] = points[crossed]
        moved = planner.bounded_move(points, trial, local, preserve_shape=True)
        if np.max(np.abs(moved - points)) < 1e-5 * spacing:
            break
        points = moved

    gap = error.max() / spacing
    if mirror_one_side:
        raise ValueError(
            f"The source half still exceeds the surface tolerance ({gap:.2f} target edge lengths)."
        )
    raise ValueError(
        f"The {'XYZ'[axis]} mirror fit still deviates by {gap:.2f} target edge lengths. "
        "Enable Mirror One Side to copy the source half, or disable symmetry to keep both shapes."
    )


def track_source(
    grid, source, library, tree, face_shells, axis, spacing, one_side, copy_layers
):
    """Track surface attributes on the original side when its topology is copied."""
    from .surface import indexed_topology, match_shells, nearest_on_shell
    from .tracking import SourceTriangles

    xyz = values(grid.vertices, "co", np.float32, 3)
    sample_ids = np.arange(len(xyz), dtype=np.int32)
    if copy_layers:
        first, second = np.split(
            values(grid.loops, "vertex_index", np.int32).reshape(-1, 4), 2
        )
        sample_ids = np.unique(first)
        parent = np.arange(len(xyz), dtype=np.int32)
        parent[second[:, ::-1]] = first
        # Indices into the compact list of planning-side vertices.
        samples = np.searchsorted(sample_ids, parent)
    points = xyz[sample_ids]
    hits = [tree.find_nearest(p) for p in points]
    matches = None
    if face_shells is not None:
        shells = indexed_topology(grid, library)[1][sample_ids]
        matches = match_shells(face_shells, shells, hits, allow_shared=copy_layers)
        for i, hit in enumerate(hits):
            if matches[i] != face_shells[hit[2]]:
                hits[i] = nearest_on_shell(
                    tree, points[i], hit[3], face_shells, matches[i], spacing
                )
    tracker = SourceTriangles(source, library, face_shells)
    seeds = tracker.locate(points, lambda point, i: hits[i])
    if copy_layers:
        seeds = seeds[samples]
        hits = [hits[i] for i in samples]
        if matches is not None:
            matches = matches[samples]
    seeds = fit_reflection(grid, axis, spacing, hits, tracker, seeds, one_side)
    if copy_layers:
        seeds = seeds[parent]
    grid.attributes.new("b_remesh_source_triangle", "INT", "POINT").data.foreach_set(
        "value", seeds
    )
    return tracker, seeds, matches


def solve(
    proxy,
    axis,
    mesh,
    library,
    tree,
    face_shells,
    to_source,
    spacing,
    target,
    *,
    marks=None,
    contours=True,
    side=1,
):
    from mathutils.bvhtree import BVHTree

    from .surface import indexed_topology, match_shells, repair_geometry, source_sampler

    side = marks.side if marks else side
    half = positive_half(proxy, axis, side)
    try:
        cage = detail.build(
            half,
            max(32, round(target / 5)),
            (tree, to_source, spacing, face_shells) if contours else None,
        )
        try:
            half.transform(to_source)
            cage.transform(to_source)
            # A cut very close to a source vertex can leave a microscopic
            # triangle. Work on the clipped side during the topology solve.
            sampling = bpy.data.objects.new("Mirror sampling half", half)
            bpy.context.collection.objects.link(sampling)
            try:
                clipped_tree = BVHTree.FromObject(
                    sampling, bpy.context.evaluated_depsgraph_get(), deform=False
                )
                half_signature, _, clipped_shells = indexed_topology(
                    half, library, source=True
                )
                grid, tracker, seeds = planner.generate(
                    cage,
                    half,
                    library,
                    clipped_tree,
                    clipped_shells,
                    spacing,
                    round(target / 2),
                    [],
                    True,
                    mirror_axis=axis,
                    alternate_cage=lambda: detail.build(
                        half,
                        max(32, round(target / 5)),
                        (tree, Matrix.Identity(4), spacing, face_shells),
                        split_long=False,
                    ),
                )
            finally:
                bpy.data.objects.remove(sampling, do_unlink=True)
        finally:
            bpy.data.meshes.remove(cage)
        try:
            repair_geometry(grid, half, tracker.sampler(seeds))
            if marks is None:
                planner.improve_stretched(grid, tracker, seeds, fixed_boundary=True)
                from . import redirection

                updated, seeds = redirection.repair(
                    grid, tracker, seeds, spacing, round(target / 2)
                )
                if updated != grid:
                    bpy.data.meshes.remove(grid)
                    grid = updated
            xyz = values(grid.vertices, "co", np.float32, 3)
            cells = values(grid.loops, "vertex_index", np.int32).reshape(-1, 4)
            edges, ids = planner.edge_table(cells)
            rim = np.unique(edges[np.bincount(ids.ravel()) == 1])
            hits = [tree.find_nearest(v.co) for v in grid.vertices]
            grid_signature, vertex_shells, _ = indexed_topology(grid, library)
            if grid_signature != half_signature:
                raise ValueError(
                    "The contour grid changed the topology of the planning half."
                )
            shells = (
                match_shells(face_shells, vertex_shells, hits, allow_shared=True)
                if face_shells is not None
                else None
            )
            sample = source_sampler(tree, face_shells, shells, spacing)
            desired = np.array(
                [sample(v.co, v.index)[0] for v in grid.vertices], dtype=np.float32
            )
            outside = desired[:, axis] * side <= 0
            if marks is not None:
                from . import marked

                outside[marked.marked_edges(grid)[0]] = True
            desired[outside] = xyz[outside]
            desired[rim, axis] = 0
            xyz = planner.bounded_move(xyz, desired, cells, preserve_shape=True)
            grid.vertices.foreach_set("co", xyz.ravel())
            grid.update()
            progress.report(0.78, "Reflecting quad rows across the symmetry plane")
            return reflected(grid, axis, spacing, marks, side=side), half_signature
        finally:
            bpy.data.meshes.remove(grid)
    finally:
        bpy.data.meshes.remove(half)

"""Fit oversampled sculpt borders to a shared, target-resolution panel network."""

import ctypes
from itertools import chain, pairwise
from pathlib import Path

import bpy
import numpy as np
from mathutils.kdtree import KDTree

from . import detail, marked, planner, progress, surface, symmetry
from .charts import sample_surface
from .face_set_loops import merge_unresolvable_sets
from .tracking import SourceTriangles

values = surface.mesh_values
PARENT = ".b_remesh_panel_parent"


def fit_over_budget(owner, source, target, engine, options):
    layer = source.attributes.get(".sculpt_face_set")
    axes = [i for i, axis in enumerate("xyz") if getattr(options, "symmetry_" + axis)]
    mirror_half = len(axes) == 1 and options.mirror_one_side and target >= 2
    # The mirrored solver has half the quad budget. A dense border network
    # can exhaust its coarse cage even on an already-remeshed input.
    limit = round(target / (2.5 * 2.2)) if mirror_half else 4 * target
    if (
        not layer
        or len(source.edges) <= limit
        or source.shape_keys
        or options.vertex_color
        or not options.plan_rows
        or not options.adapt_count
        or options.flow_lines
        or (axes and not mirror_half)
        or surface.guided.has_flow_guides(source)
    ):
        return None
    regions = values(layer.data, "value", np.int32)
    if not len(regions) or np.ptp(regions) == 0:
        return None
    if options.materials and source.attributes.get("material_index") and np.ptp(
        values(source.polygons, "material_index", np.int32)
    ):
        return None
    try:
        borders, _ = panel_edges(source, regions)
    except ValueError:
        return None
    if len(borders) <= limit:
        return None
    explicit = surface.edge_marks(source, options.normals)
    if explicit and len(explicit.pairs) >= target:
        return None
    if mirror_half:
        return mirrored_panels(owner, source, target, engine, options, axes[0])
    return build(owner, source, target, engine, explicit)


def mirrored_panels(owner, source, target, engine, options, axis):
    progress.report(0.09, "Cutting the planning half for mirrored face sets")
    marks = surface.edge_marks(source, options.normals, [".sculpt_face_set"])
    marks.prepare_symmetry(source, axis, copy_one_side=True, source_side=getattr(options, "mirror_side", 0))
    side = marks.side
    xyz = values(source.vertices, "co", np.float32, 3)
    tolerance = 4 * np.finfo(np.float32).eps * np.ptp(xyz, axis=0).max()
    if xyz[:, axis].min() >= -tolerance or xyz[:, axis].max() <= tolerance:
        raise ValueError(
            "The local symmetry plane misses the mesh. Check the object origin."
        )
    half = symmetry.positive_half(
        source, axis, side, tolerance=tolerance, polygon_layer=PARENT
    )
    grid = result = None
    try:
        for mat in source.materials:
            half.materials.append(mat)
        lib = ctypes.CDLL(str(Path(engine).with_name("BRemeshField.dll")))
        signature, _, shells = surface.indexed_topology(source, lib, source=True)
        expected = symmetry.doubled_topology(
            surface.indexed_topology(half, lib, source=True)[0]
        )
        explicit = surface.edge_marks(half, options.normals)
        grid = build(owner, half, round(target / 2), engine, explicit, mirror_axis=axis)
        progress.report(0.79, "Welding mirrored quad rows")
        pitch = np.sqrt(
            values(half.polygons, "area", np.float32).sum(dtype=float) / (target / 2)
        )
        result = symmetry.reflected(grid, axis, pitch, side=side)
        if surface.topology(result) != expected:
            raise ValueError(
                "The reflected grid changed the topology of the planning half."
            )

        # reflected() keeps the original vertices first and reverses each
        # copied face's winding. This gives an exact map back to the half.
        cells = values(result.loops, "vertex_index", np.int32).reshape(-1, 4)
        original, reflected = np.split(cells, 2)
        parent = np.arange(len(result.vertices), dtype=np.int32)
        parent[reflected[:, ::-1]] = original
        source_keys = planner.edge_keys(*values(grid.edges, "vertices", np.int32, 2).T)
        lookup = np.argsort(source_keys)
        keys = planner.edge_keys(
            *parent[values(result.edges, "vertices", np.int32, 2)].T
        )
        edge_parent = lookup[np.searchsorted(source_keys[lookup], keys)]
        for name in ("use_seam", "use_edge_sharp"):
            result.edges.foreach_set(
                name, values(grid.edges, name, np.bool_)[edge_parent]
            )
        for name in ("crease_edge", "bevel_weight_edge", surface.GUIDE):
            layer = grid.attributes.get(name)
            if layer is not None:
                dtype = np.bool_ if layer.data_type == "BOOLEAN" else np.float32
                result.attributes.new(name, layer.data_type, "EDGE").data.foreach_set(
                    "value", values(layer.data, "value", dtype)[edge_parent]
                )
        labels = values(grid.attributes[".sculpt_face_set"].data, "value", np.int32)
        result.attributes.new(".sculpt_face_set", "INT", "FACE").data.foreach_set(
            "value", np.tile(labels, 2)
        )
        prepare_layers(source, result)
        for name, dtype in (("material_index", np.int32), ("use_smooth", np.bool_)):
            result.polygons.foreach_set(
                name, np.tile(values(grid.polygons, name, dtype), 2)
            )

        progress.report(0.88, "Transferring the planning side's surface data")
        tracker = SourceTriangles(source, lib, shells)
        half_ids = values(
            grid.attributes["b_remesh_source_triangle"].data, "value", np.int32
        )
        # The clipped planning mesh is triangulated, so its triangle and
        # polygon indices agree. The stored parent addresses the uncut input.
        polygons = values(half.attributes[PARENT].data, "value", np.int32)[half_ids]
        points = values(result.vertices, "co", np.float32, 3)[: len(grid.vertices)]
        hits, seeds = tracker.walk(points, tracker.first[polygons])
        if np.linalg.norm(points - hits, axis=1).max() > pitch:
            raise ValueError(
                "A mirrored panel vertex left the original planning surface."
            )
        seeds = seeds[parent]
        result.attributes.new(
            "b_remesh_source_triangle", "INT", "POINT"
        ).data.foreach_set("value", seeds)
        sample_surface(
            source,
            result,
            has_groups=bool(owner.vertex_groups),
            tracked=(tracker, seeds),
            mirror_source=(axis, side),
        )
        result["b_remesh_loop_result"] = grid["b_remesh_loop_result"]
        result["b_remesh_mirror_source"] = ("+" if side == 1 else "−") + "XYZ"[axis]
        if expected != signature:
            result["b_remesh_mirrored_topology"] = True
        result.update()
        completed, result = result, None
        return completed
    finally:
        for temporary in (result, grid, half):
            if temporary is not None:
                bpy.data.meshes.remove(temporary)


def shared_incidence(mesh, *, open_half=False):
    corners = values(mesh.loops, "edge_index", np.int32)
    counts = np.bincount(corners, minlength=len(mesh.edges))
    if np.any(counts != 2) and not (
        open_half and np.all((counts == 2) | (counts == 1))
    ):
        raise ValueError("Shared panel curves require a closed two-sided surface.")
    shared = counts == 2
    offsets = (np.cumsum(counts) - counts)[shared]
    faces = np.repeat(
        np.arange(len(mesh.polygons), dtype=np.int32),
        values(mesh.polygons, "loop_total", np.int32),
    )
    incident = faces[np.argsort(corners, kind="stable")[offsets[:, None] + [0, 1]]]
    return values(mesh.edges, "vertices", np.int32, 2)[shared], incident


def panel_edges(mesh, regions, *, open_half=False):
    edges, incident = shared_incidence(mesh, open_half=open_half)
    pairs = np.sort(regions[incident], axis=1)
    border = pairs[:, 0] != pairs[:, 1]
    return edges[border], pairs[border]


def shared_curves(xyz, edges, sides, pitch, locked):
    """Trace each interface once. Keep branches, corners and the ends of open arcs."""
    neighbors = {}
    for i, (a, b) in enumerate(edges):
        neighbors.setdefault(int(a), []).append(i)
        neighbors.setdefault(int(b), []).append(i)
    joints = {
        v
        for v, incident in neighbors.items()
        if len(incident) != 2
        or v in locked
        or not np.array_equal(sides[incident[0]], sides[incident[1]])
    }
    visited = np.zeros(len(edges), bool)
    segments = {}
    for start in chain(joints, neighbors):
        for first in neighbors[start]:
            if visited[first]:
                continue
            path = [start]
            i = first
            while not visited[i]:
                visited[i] = True
                a, b = edges[i]
                end = int(b if a == path[-1] else a)
                path.append(end)
                if end in joints or end == start:
                    break
                a, b = neighbors[end]
                i = b if i == a else a
            p = xyz[path].astype(float)
            # A bounded midpoint lerp removes single-sample teeth. Retain
            # isolated corners and limit motion even on sparsely sampled arcs.
            if len(p) > 3:
                d = np.diff(p, axis=0)
                direction = planner.unit(d)
                corner = np.einsum("ij,ij->i", direction[:-1], direction[1:]) < 0.65
                repeated = np.r_[False, corner[:-1]] | np.r_[corner[1:], False]
                delta = 0.25 * (d[1:] - d[:-1])
                delta[corner & ~repeated] = 0
                delta *= np.minimum(
                    1, 0.2 * pitch / np.maximum(np.linalg.norm(delta, axis=1), 1e-20)
                )[:, None]
                p[1:-1] += delta
            # Split at the largest chord deviation and limit arc length.
            length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            keep = [0, len(path) - 1]
            stack = [(0, len(path) - 1)]
            while stack:
                a, b = stack.pop()
                if b <= a + 1:
                    continue
                v = p[b] - p[a]
                q = p[a + 1 : b] - p[a]
                t = np.clip((q @ v) / max(v @ v, 1e-30), 0, 1)
                error = np.linalg.norm(q - t[:, None] * v, axis=1)
                far = int(error.argmax())
                if error[far] > 0.45 * pitch:
                    cut = a + 1 + far
                elif length[b] - length[a] > 4 * pitch:
                    cut = int(
                        np.clip(
                            length.searchsorted((length[a] + length[b]) / 2),
                            a + 1,
                            b - 1,
                        )
                    )
                else:
                    continue
                keep.append(cut)
                stack.extend(((a, cut), (cut, b)))
            if path[0] == path[-1] and len(keep) < 4:
                keep.extend((len(path) // 3, 2 * len(path) // 3))
            keep = sorted(set(keep))
            line = p[keep]
            segments.setdefault(tuple(sides[first]), []).extend(pairwise(line))
    return np.fromiter(sorted(joints), np.int32), segments


def fit_borders(xyz, tri, edges, sides, curves, pitch, locked):
    degree = np.bincount(edges.ravel(), minlength=len(xyz))
    fitted = xyz.copy()
    # Junctions keep their shared position. A degree-two vertex can follow
    # only the curve between its own two source panels.
    for key, group in group_sides(sides):
        lines = curves.get(key)
        if not lines:
            continue
        lines = np.asarray(lines)
        mids = lines.mean(axis=1)
        tree = KDTree(len(lines))
        for i, mid in enumerate(mids):
            tree.insert(mid, i)
        tree.balance()
        for v in np.unique(edges[group]):
            if degree[v] != 2 or locked[v]:
                continue
            ids = [i for _, i, _ in tree.find_n(xyz[v], min(8, len(mids)))]
            a = lines[ids, 0]
            d = lines[ids, 1] - a
            t = np.clip(
                np.sum((xyz[v] - a) * d, axis=1)
                / np.maximum(np.sum(d * d, axis=1), 1e-30),
                0,
                1,
            )
            shifts = a + t[:, None] * d - xyz[v]
            shift = shifts[np.argmin(np.sum(shifts * shifts, axis=1))]
            fitted[v] += shift * min(1, 0.5 * pitch / max(np.linalg.norm(shift), 1e-20))
    return planner.bounded_move(xyz, fitted, tri, preserve_shape=True)


def group_sides(sides):
    order = np.lexsort(sides.T[::-1])
    for ids in np.split(
        order, np.flatnonzero(np.any(np.diff(sides[order], axis=0), axis=1)) + 1
    ):
        if len(ids):
            yield tuple(sides[ids[0]]), ids


def build(owner, source, target, engine, explicit, *, mirror_axis=None):
    progress.report(0.12, "Simplifying shared face-set curves")
    lib = ctypes.CDLL(str(Path(engine).with_name("BRemeshField.dll")))
    signature, _, face_shells = surface.indexed_topology(source, lib, source=True)
    prepared, merged = merge_unresolvable_sets(source, target, over_budget=True)
    try:
        regions = values(
            (prepared or source).attributes[".sculpt_face_set"].data, "value", np.int32
        )
    finally:
        if prepared:
            bpy.data.meshes.remove(prepared)
    # Distinguish disconnected panels with the same painted ID, including
    # nearby shells with identically named panels.
    edges, lr = shared_incidence(source, open_half=mirror_axis is not None)
    same = regions[lr[:, 0]] == regions[lr[:, 1]]
    patches = surface.connected_faces(len(regions), *lr[same].T)
    seams = edges[~same]
    sides = np.sort(patches[lr[~same]], axis=1)
    tracker = SourceTriangles(source, lib, face_shells)
    pitch = np.sqrt(
        values(source.polygons, "area", np.float32).sum(dtype=float) / target
    )
    pins, curves = shared_curves(
        tracker.xyz,
        seams,
        sides,
        pitch,
        set(explicit.pairs.ravel()) if explicit else set(),
    )
    budget = max(4, round(target / 2.48))
    print(
        f"B-remesh panel curves: {len(seams):,} border edges, {len(pins):,} junction or marked vertices, "
        f"{merged:,} sub-quad patches merged",
        flush=True,
    )
    # Reserve space for panel interiors and explicit artist marks. Prefer
    # junctions between the largest panels if the source is highly fragmented.
    if len(pins) > target // 12:
        areas = np.bincount(
            patches, weights=values(source.polygons, "area", np.float32)
        )
        priority = np.zeros(len(tracker.xyz))
        np.maximum.at(priority, seams.ravel(), np.repeat(areas[sides].min(axis=1), 2))
        pins = pins[np.argsort(-priority[pins], kind="stable")[: target // 12]]
    source_patches = np.unique(patches)
    rim_pins = mirror_rim(source) if mirror_axis is not None else np.empty(0, np.int32)
    for attempt in range(4):
        progress.report(
            0.25 + 0.10 * attempt, f"Reducing the panel cage (pass {attempt + 1})"
        )
        proxy, _ = surface.manifold_proxy(
            tracker.xyz,
            tracker.tris,
            budget,
            explicit,
            pins=np.union1d(pins, rim_pins),
            triangle_parents=np.arange(len(tracker.tris), dtype=np.int32),
        )
        out = None
        try:
            if surface.topology(proxy) != signature:
                raise ValueError("The panel cage changed source shell topology.")
            parents = values(proxy.attributes[PARENT].data, "value", np.int32)
            patch = patches[tracker.polygons[parents]]
            missing = np.setdiff1d(source_patches, patch)
            if len(missing) and attempt == 0:
                # A small panel can lie entirely inside a coarse face. Keep
                # one source triangle in each such island on the next solve.
                tri_patches = patches[tracker.polygons]
                choices = np.flatnonzero(np.isin(tri_patches, missing))
                corners = tracker.xyz[tracker.tris[choices]]
                area = np.linalg.norm(
                    np.cross(
                        corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
                    ),
                    axis=1,
                )
                order = choices[np.argsort(-area, kind="stable")]
                _, first = np.unique(tri_patches[order], return_index=True)
                pins = np.union1d(pins, tracker.tris[order[first]].ravel())
                continue
            edges, pairs = panel_edges(proxy, patch, open_half=mirror_axis is not None)
            tri = values(proxy.loops, "vertex_index", np.int32).reshape(-1, 3)
            xyz = values(proxy.vertices, "co", np.float32, 3)
            fixed = np.zeros(len(xyz), bool)
            if mirror_axis is not None:
                rim = mirror_rim(proxy)
                fixed[rim] = True
                xyz[rim, mirror_axis] = 0
            sharp = np.empty((0, 2), np.int32)
            if explicit:
                explicit.check_proxy(proxy)
                sharp, labels = marked.marked_edges(proxy)
                fixed[sharp] = True
            progress.report(
                0.30 + 0.10 * attempt,
                f"Building shared panel rows (pass {attempt + 1})",
            )
            fitted = fit_borders(xyz, tri, edges, pairs, curves, pitch, fixed)
            proxy.vertices.foreach_set("co", fitted.ravel())
            proxy.update()
            # Mark each shared edge once. Original explicit edge labels occupy
            # the first range so every sharp, seam, crease or guide survives.
            is_paint = ~np.isin(
                planner.edge_keys(*edges.T), planner.edge_keys(*sharp.T)
            )
            n = len(sharp)
            all_edges = np.vstack((sharp, edges[is_paint]))
            all_labels = np.r_[
                labels if n else [], np.arange(n + 1, len(all_edges) + 1)
            ].astype(np.int32)
            marked.write_labels(proxy, all_edges, all_labels)
            out = detail.build(
                proxy, target, split_long=False, region_rows=True, panel_parents=parents
            )
            count = len(out.polygons)
            print(
                f"B-remesh panel cage: {len(proxy.polygons):,} triangles, {count:,} quads",
                flush=True,
            )
            if abs(count - target) > max(2, 0.025 * target):
                old_budget = budget
                if len(proxy.polygons) > 1.05 * budget and count > target:
                    pins = pins[::2]
                budget = max(4, round(budget * target / count))
                if budget == old_budget or attempt == 3:
                    raise ValueError(
                        f"The shared panel cage needs {count:,} quads at this resolution."
                    )
                continue
            progress.report(0.72, "Fitting panel rows to the input surface")
            finish(
                source,
                owner,
                out,
                tracker,
                explicit,
                regions,
                signature,
                pitch,
                mirror_axis,
            )
            out["b_remesh_loop_result"] = (
                f"Shared panel curves. {merged:,} sub-quad patches merged. "
                f"{len(np.unique(regions[tracker.polygons[parents]])):,} face sets retained"
            )
            result, out = out, None
            return result
        finally:
            bpy.data.meshes.remove(proxy)
            if out is not None:
                bpy.data.meshes.remove(out)


def mirror_rim(mesh):
    uses = np.bincount(
        values(mesh.loops, "edge_index", np.int32), minlength=len(mesh.edges)
    )
    return np.unique(values(mesh.edges, "vertices", np.int32, 2)[uses == 1])


def finish(
    source, owner, mesh, tracker, explicit, regions, signature, pitch, mirror_axis
):
    parents = values(mesh.attributes[PARENT].data, "value", np.int32)
    cells = values(mesh.loops, "vertex_index", np.int32).reshape(-1, 4)
    xyz = values(mesh.vertices, "co", np.float32, 3)
    # A decimated face can span many source triangles. Start a walk from
    # each incident parent and select the nearest hit on that connected sheet.
    corners = cells.ravel()
    hits, located = tracker.walk(xyz[corners], np.repeat(parents, 4))
    dist = np.linalg.norm(hits - xyz[corners], axis=1)
    order = np.lexsort((dist, corners))
    best = order[np.r_[True, np.diff(corners[order]) != 0]]
    hit, seeds = hits[best], located[best]
    edge, parent = marked.marked_edges(mesh)
    rim = mirror_rim(mesh) if mirror_axis is not None else np.empty(0, np.int32)
    if mirror_axis is not None:
        hit[rim] = xyz[rim]
        crossed = (xyz[:, mirror_axis] * hit[:, mirror_axis]) <= 0
        hit[crossed] = xyz[crossed]
    if explicit:
        hit[edge[parent <= len(explicit.labels)]] = xyz[
            edge[parent <= len(explicit.labels)]
        ]
    xyz = planner.bounded_move(xyz, hit, cells, preserve_shape=True)
    mesh.vertices.foreach_set("co", xyz.ravel())
    mesh.update()
    surface.repair_geometry(mesh, source, tracker.sampler(seeds))
    xyz = values(mesh.vertices, "co", np.float32, 3)
    if mirror_axis is not None:
        # A diagonal between two rim vertices can put its new midpoint
        # exactly on the mirror plane. Only the boundary may be welded.
        column = tracker.xyz[:, mirror_axis]
        sign = np.sign(column[np.argmax(np.abs(column))])
        touching = xyz[:, mirror_axis] * sign <= 0
        touching[rim] = False
        if explicit:
            touching[edge[parent <= len(explicit.labels)]] = False
        if np.any(touching):
            trial = xyz.copy()
            edges, _ = planner.edge_table(cells)
            length = np.linalg.norm(xyz[edges[:, 0]] - xyz[edges[:, 1]], axis=1)
            clearance = np.full(len(xyz), 0.01 * pitch)
            np.minimum.at(clearance, edges.ravel(), np.repeat(0.05 * length, 2))
            trial[touching, mirror_axis] = sign * clearance[touching]
            xyz = planner.bounded_move(xyz, trial, cells, preserve_shape=True)
            mesh.vertices.foreach_set("co", xyz.ravel())
            mesh.update()
    nearest, seeds = tracker.walk(xyz, seeds)
    distance = np.linalg.norm(nearest - xyz, axis=1) / pitch
    miss = distance.max()
    if 0.75 < miss <= 1.5:
        fixed = (
            np.union1d(rim, edge[parent <= len(explicit.labels)]) if explicit else rim
        )
        if planner.refit_patch_neighborhoods(
            xyz, cells, tracker, seeds, fixed, pitch, np.flatnonzero(distance > 0.75)
        ):
            mesh.vertices.foreach_set("co", xyz.ravel())
            mesh.update()
            nearest, seeds = tracker.walk(xyz, seeds)
            miss = np.linalg.norm(nearest - xyz, axis=1).max() / pitch
    if miss > 0.75:
        raise ValueError(
            f"A simplified panel vertex is {miss:.2f} target edge lengths from its source sheet."
        )
    if surface.topology(mesh) != signature:
        raise ValueError("The projected panels changed source shell topology.")
    if explicit:
        keep = parent <= len(explicit.labels)
        marked.write_labels(mesh, edge[keep], parent[keep])
        explicit.apply(mesh)
    elif mesh.attributes.get(marked.LAYER):
        mesh.attributes.remove(mesh.attributes[marked.LAYER])
    mesh.attributes.remove(mesh.attributes[PARENT])
    mesh.attributes.new("b_remesh_source_triangle", "INT", "POINT").data.foreach_set(
        "value", seeds
    )
    mesh.attributes.new(".sculpt_face_set", "INT", "FACE").data.foreach_set(
        "value", regions[tracker.polygons[parents]]
    )
    prepare_layers(source, mesh)
    if source.attributes.get("material_index"):
        mesh.polygons.foreach_set(
            "material_index",
            values(source.polygons, "material_index", np.int32)[
                tracker.polygons[parents]
            ],
        )
    mesh.polygons.foreach_set(
        "use_smooth",
        values(source.polygons, "use_smooth", np.bool_)[tracker.polygons[parents]],
    )
    if mirror_axis is not None:
        # Sample the complete reflected grid once, using the original mesh's
        # corner normals and UVs and the clipped polygons' source indices.
        return
    sample_surface(
        source, mesh, has_groups=bool(owner.vertex_groups), tracked=(tracker, seeds)
    )
    mesh.update()


def prepare_layers(source, mesh):
    for material in source.materials:
        mesh.materials.append(material)
    for uv in source.uv_layers:
        layer = mesh.uv_layers.new(name=uv.name, do_init=False)
        layer.active_render = uv.active_render
        if source.uv_layers.active == uv:
            mesh.uv_layers.active = layer
    for color in source.color_attributes:
        layer = mesh.color_attributes.new(color.name, color.data_type, color.domain)
        if source.color_attributes.active_color == color:
            mesh.color_attributes.active_color = layer
    if source.attributes.get(".sculpt_mask"):
        mesh.attributes.new(".sculpt_mask", "FLOAT", "POINT")

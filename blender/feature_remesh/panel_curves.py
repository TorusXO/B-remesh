"""Fit oversampled sculpt borders to a shared, target-resolution panel network."""

import ctypes
from copy import copy
from heapq import heapify, heappop, heappush
from itertools import chain, pairwise
from pathlib import Path

import bpy
import numpy as np
from mathutils.kdtree import KDTree

from . import detail, marked, mirror_rows, planner, progress, surface, symmetry
from .charts import sample_surface
from .cage_cache import PanelReducer
from .face_set_loops import merged_regions
from .tracking import SourceTriangles

values = surface.mesh_values
PARENT = ".b_remesh_panel_parent"


def fit_over_budget(owner, source, target, engine, options):
    from .border_preview import BorderPlan, MODE
    approved = source.attributes.get(MODE)
    if approved is not None and np.any(values(approved.data, "value", np.int32)):
        if source.shape_keys:
            raise ValueError("Apply border simplification on a mesh without shape keys")
        if (options.vertex_color or options.flow_lines or surface.guided.has_flow_guides(source)
                or any(getattr(options, "symmetry_" + a) for a in "xyz")):
            raise ValueError("Applied panel borders require disabling Mirror, flow guides and vertex-color density")
        plan = BorderPlan(source, target, split_normals=options.normals, materials=options.materials)
        if any(plan.editable):
            if (getattr(options, "fast_panel_cage", False) and not plan.fixed_edges.any()
                    and surface.triangle_count(source) >= 16 * max(4, round(target / 2.48))):
                try:
                    return build(owner, source, target, engine, None, approved=plan, staged=True)
                except (ValueError, RuntimeError) as exc:
                    print(f"B-remesh retrying with the full panel input: {exc}", flush=True)
            return build(owner, source, target, engine, None, approved=plan)
    layer = source.attributes.get(".sculpt_face_set")
    axes = [i for i, axis in enumerate("xyz") if getattr(options, "symmetry_" + axis)]
    mirror_half = len(axes) == 1 and options.mirror_one_side and target >= 2
    # The mirrored solver has half the quad budget. A dense border network
    # can exhaust its coarse cage even on an already-remeshed input.
    # A repaired surface may still have thousands of oversampled painted
    # edges. Offer the same shared curves on a dense full mesh by opt-in.
    # The 16x budget for the optional intermediate decimation above does
    # not apply here. A single cage can also separate touching vertex fans.
    dense_panels = (getattr(options, "fast_panel_cage", False) and not axes
                    and surface.triangle_count(source) > 2 * target)
    limit = round(target / (2.5 * 2.2)) if mirror_half or dense_panels else 4 * target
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
        incidence = shared_incidence(source)
    except ValueError:
        return None
    left, right = incidence[1].T
    border_count = np.count_nonzero(regions[left] != regions[right])
    if border_count <= limit:
        return None
    explicit = surface.edge_marks(source, options.normals)
    if explicit and len(explicit.pairs) >= target:
        return None
    if mirror_half:
        del incidence, left, right
        return mirrored_panels(owner, source, target, engine, options, axes[0])
    if dense_panels and border_count <= 4 * target:
        try:
            return build(owner, source, target, engine, explicit, incidence=incidence)
        except (ValueError, RuntimeError) as exc:
            print(f"B-remesh trying the standard face-set solver: {exc}", flush=True)
            return None
    return build(owner, source, target, engine, explicit, incidence=incidence)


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


def curve_paths(edges, sides, locked):
    """Trace each interface once, splitting at junctions and protected vertices."""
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
    paths = []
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
            paths.append((path, first))
    return np.fromiter(sorted(joints), np.int32), paths


def curve_samples(p, closed, tolerance, max_length):
    # Split at the largest chord deviation and limit arc length.
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    keep = [0, len(p) - 1]
    stack = [(0, len(p) - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        v = p[b] - p[a]
        q = p[a + 1 : b] - p[a]
        t = np.clip((q @ v) / max(v @ v, 1e-30), 0, 1)
        error = np.linalg.norm(q - t[:, None] * v, axis=1)
        far = int(error.argmax())
        if error[far] > tolerance:
            cut = a + 1 + far
        elif length[b] - length[a] > max_length:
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
    if closed and len(keep) < 4:
        keep.extend((len(p) // 3, 2 * len(p) // 3))
    return sorted(set(keep))


def shared_curves(xyz, edges, sides, pitch, locked):
    joints, paths = curve_paths(edges, sides, locked)
    segments = {}
    for path, first in paths:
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
        line = p[curve_samples(p, path[0] == path[-1], 0.45 * pitch, 4 * pitch)]
        segments.setdefault(tuple(sides[first]), []).extend(pairwise(line))
    return joints, segments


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


def repair_panel_input(source, tracker, lib, pins, explicit):
    # Two polygons can share the endpoints of a private tessellation diagonal.
    # Preserve each polygon's triangles and their source IDs before splitting
    # vertices whose incident faces form disconnected fans.
    xyz, tris, _, parents = marked.separate_diagonals_with_parents(source, tracker.xyz, tracker.tris, None)
    keys = planner.edge_keys(tris, np.roll(tris, -1, axis=1)).ravel()
    order = np.argsort(keys, kind="stable").astype(np.int32)
    ordered = keys[order]
    if np.any(ordered[2:] == ordered[:-2]):
        return None
    compact = np.array(tris, dtype=np.int32, order="C", copy=True)
    originals = surface.split_vertex_fans(lib, compact, order)
    if parents is None and len(originals) == len(xyz) and len(np.unique(originals)) == len(xyz):
        return None
    points = xyz[originals]
    mesh = surface.indexed_mesh("Repaired panel input", points, compact)
    try:
        signature, _, face_shells = surface.indexed_topology(mesh, lib, source=True)
    finally:
        bpy.data.meshes.remove(mesh)
    if explicit:
        explicit.stitch(tris, np.arange(len(tris), dtype=np.int32), compact)
    pins = np.flatnonzero(np.isin(originals, pins))
    if parents is None:
        parents = np.arange(len(tris), dtype=np.int32)
    if face_shells is not None:
        polygon = tracker.polygons[parents]
        shells = np.full(len(source.polygons), -1, dtype=np.int32)
        shells[polygon] = face_shells
        if np.any(shells[polygon] != face_shells):
            raise ValueError("Repair would split a source polygon between disconnected shells.")
        face_shells = shells
    return points, compact, parents, signature, face_shells, pins


def intermediate_cage(reducer, patch_ids, source_patches, pins, budget, signature):
    # Keep a representative source triangle available for each later panel
    # retry. Release its vertices on passes where the panel already survives.
    tri, xyz = reducer.triangles, reducer.xyz
    areas = np.empty(len(tri), np.float32)
    for start in range(0, len(tri), 131072):
        block = slice(start, start + 131072)
        a, b, c = xyz[tri[block]].transpose(1, 0, 2)
        areas[block] = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    labels = patch_ids[reducer.parents]
    peak = np.full(labels.max() + 1, -1, np.float32)
    np.maximum.at(peak, labels, areas)
    ties = np.flatnonzero(areas == peak[labels])
    _, first = np.unique(labels[ties], return_index=True)
    reserved = np.union1d(pins, tri[ties[first]].ravel())
    coarse = reducer.reduce(4 * budget, reserved)
    try:
        if surface.topology(coarse) != signature:
            raise ValueError("The intermediate cage changed shell topology")
        points = values(coarse.vertices, "co", np.float32, 3)
        cells = values(coarse.loops, "vertex_index", np.int32).reshape(-1, 3)
        parents = values(coarse.attributes[PARENT].data, "value", np.int32)
    finally:
        bpy.data.meshes.remove(coarse)
    if not np.array_equal(np.unique(patch_ids[parents]), source_patches):
        raise ValueError("A panel disappeared in the intermediate cage")

    tree = KDTree(len(points))
    for i, point in enumerate(points):
        tree.insert(point, i)
    tree.balance()
    mapping = np.full(len(xyz), -1, np.int32)
    ambiguous = {}
    for v in reserved:
        point = xyz[v]
        hits = tree.find_n(point, 2)
        if not np.array_equal(points[hits[0][1]], point):
            raise ValueError("The intermediate cage moved a required panel vertex")
        if len(hits) == 1 or not np.array_equal(points[hits[1][1]], point):
            mapping[v] = hits[0][1]
        else:
            ambiguous[v] = [j for _, j, _ in tree.find_range(point, 1e-6)
                            if np.array_equal(points[j], point)]
    if ambiguous:
        # Coincident shells can have distinct vertices at the same location.
        # Match their incident source faces before reusing a vertex index.
        vertex_ids = np.array(list(ambiguous))
        face_ids, corners = np.nonzero(np.isin(tri, vertex_ids))
        incident = {v: set() for v in ambiguous}
        for face, corner in zip(face_ids, corners):
            incident[tri[face, corner]].add(reducer.parents[face])
        for v, candidates in ambiguous.items():
            faces = cells[np.isin(parents, list(incident[v]))]
            matches = np.intersect1d(faces, candidates)
            if len(matches) != 1:
                raise ValueError("A coincident panel anchor could not be mapped to its source sheet")
            mapping[v] = matches[0]
    if len(np.unique(mapping[reserved])) != len(reserved):
        raise ValueError("The intermediate cage merged distinct panel anchors")
    print(f"B-remesh using {len(cells):,} intermediate triangles for panel retries", flush=True)
    return PanelReducer(points, cells, parents, None, progress.cage_cache), mapping


def build(owner, source, target, engine, explicit, *, mirror_axis=None, approved=None,
          staged=False, incidence=None):
    progress.report(0.12, "Simplifying shared face-set curves")
    lib = ctypes.CDLL(str(Path(engine).with_name("BRemeshField.dll")))
    repaired = None
    if approved is not None:
        regions, patches, pitch = approved.labels, approved.patches, approved.pitch
        pins, curves, fixed = approved.guides()
        explicit = marked.EdgeMarks(source, np.flatnonzero(fixed), approved.channels) if fixed.any() else None
        merged = 0
        border_count = sum(len(path) - 1 for path in approved.paths)
        try:
            signature, _, face_shells = surface.indexed_topology(source, lib, source=True)
        except ValueError:
            source.calc_loop_triangles()
            tri = values(source.loop_triangles, "vertices", np.int32, 3)
            mapping = {"anchors": pins}
            xyz, tri, signature, face_shells, shell_pins, _ = surface._stitched_surface(
                source, approved.xyz, tri, lib, explicit, round(target / 2.48), panel_map=mapping)
            pins = np.union1d(mapping["anchors"], shell_pins).astype(np.int32)
            repaired = xyz, tri, mapping["parents"]
        tracker = SourceTriangles(source, lib, face_shells)
    else:
        signature, _, face_shells = surface.indexed_topology(source, lib, source=True)
        # The budget check, patch merge and curve tracing all use the same
        # edge-to-face map. Only a clipped mirror half needs its own map.
        edges, lr = incidence or shared_incidence(source, open_half=mirror_axis is not None)
        labels = values(source.attributes[".sculpt_face_set"].data, "value", np.int32)
        regions, merged = merged_regions(source, target, labels, *lr.T, over_budget=True)
        # Distinguish disconnected panels with the same painted ID, including
        # nearby shells with identically named panels.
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
        border_count = len(seams)
    budget = max(4, round(target / 2.48))
    print(
        f"B-remesh panel curves: {border_count:,} border edges, {len(pins):,} junction or marked vertices, "
        f"{merged:,} sub-quad patches merged",
        flush=True,
    )
    # Reserve space for panel interiors and explicit artist marks. Prefer
    # junctions between the largest panels if the source is highly fragmented.
    if approved is None and len(pins) > target // 12:
        areas = np.bincount(
            patches, weights=values(source.polygons, "area", np.float32)
        )
        priority = np.zeros(len(tracker.xyz))
        np.maximum.at(priority, seams.ravel(), np.repeat(areas[sides].min(axis=1), 2))
        pins = pins[np.argsort(-priority[pins], kind="stable")[: target // 12]]
    source_patches = np.unique(patches)
    xyz_source, triangles = tracker.xyz, tracker.tris
    triangle_ids = np.arange(len(triangles), dtype=np.int32)
    if repaired is None and mirror_axis is None:
        fixed_input = repair_panel_input(source, tracker, lib, pins, explicit)
        if fixed_input is not None:
            xyz, tri, parents, signature, face_shells, pins = fixed_input
            repaired = xyz, tri, parents
            tracker = SourceTriangles(source, lib, face_shells)
            print("B-remesh cleaned the panel input on a working copy; original triangle IDs retained.",
                  flush=True)
    if repaired is not None:
        xyz_source, triangles, triangle_ids = repaired
        source_patches = np.unique(patches[tracker.polygons[triangle_ids]])
    proxy_marks = explicit
    remap = None
    rim_pins = np.empty(0, np.int32)
    if mirror_axis is not None:
        boundary = rim_edges(source)
        contacts = np.intersect1d(boundary, seams)
        if explicit:
            contacts = np.union1d(contacts, np.intersect1d(boundary, explicit.pairs))
        anchors = mirror_anchors(xyz_source, boundary, contacts, pitch)
        triangles, triangle_ids, survivors = simplify_rim(xyz_source, triangles, boundary, anchors)
        used, compact = np.unique(triangles, return_inverse=True)
        remap = np.searchsorted(used, survivors)
        xyz_source, triangles = xyz_source[used], compact.reshape(-1, 3)
        column = xyz_source[:, mirror_axis]
        side = np.sign(column[np.argmax(np.abs(column))])
        rim_pins = np.unique(remap[boundary])
        if explicit:
            proxy_marks = copy(explicit)
            proxy_marks.pairs = remap[explicit.pairs]
    passes = 6 if approved is not None else 4
    fold_retries = 0
    reducer = PanelReducer(xyz_source, triangles, triangle_ids, proxy_marks, progress.cage_cache)
    stage_map = None
    if staged:
        reducer, stage_map = intermediate_cage(reducer, patches[tracker.polygons], source_patches,
                                               pins, budget, signature)
    for attempt in range(passes):
        progress.report(
            0.25 + 0.07 * attempt, f"Reducing the panel cage (pass {attempt + 1})"
        )
        pinned = np.union1d(pins if remap is None else remap[pins], rim_pins)
        if stage_map is not None:
            pinned = stage_map[pinned]
            if np.any(pinned < 0):
                raise ValueError("A refinement requires an original vertex outside the intermediate cage")
        proxy = reducer.reduce(budget, pinned)
        out = None
        try:
            if approved is not None:
                frame = surface.normalized_frame(proxy, ())
                proxy.transform(frame)
                try:
                    actual = surface.topology(proxy, clean=True)
                except surface.NonManifoldVertices as issue:
                    if not issue.faces or attempt == passes - 1:
                        raise
                    parents = values(proxy.attributes[PARENT].data, "value", np.int32)[issue.faces]
                    nearby = triangles[np.isin(triangle_ids, parents)]
                    neighborhood = np.isin(triangles, nearby).any(axis=1)
                    expanded = np.union1d(pins, triangles[neighborhood].ravel())
                    if len(expanded) == len(pins):
                        raise
                    pins = expanded
                    print(f"B-remesh rebuilding the panel cage around {len(parents):,} affected triangles",
                          flush=True)
                    continue
                finally:
                    proxy.transform(frame.inverted())
            else:
                actual = surface.topology(proxy)
            if actual != signature:
                raise ValueError("The panel cage changed source shell topology.")
            parents = values(proxy.attributes[PARENT].data, "value", np.int32)
            patch = patches[tracker.polygons[parents]]
            missing = np.setdiff1d(source_patches, patch)
            if approved is not None and len(missing):
                print(f"B-remesh cage pass {attempt + 1}: {len(missing)} missing panel patches", flush=True)
            if len(missing) and (attempt == 0 or approved is not None):
                # A small panel can lie entirely inside a coarse face. Keep
                # one source triangle in each such island on the next solve.
                if approved is not None and attempt == passes - 1:
                    raise ValueError("A panel disappeared during cage simplification. Increase Quad Count.")
                tri_patches = patches[tracker.polygons[triangle_ids]]
                choices = np.flatnonzero(np.isin(tri_patches, missing))
                corners = xyz_source[triangles[choices]]
                area = np.linalg.norm(
                    np.cross(
                        corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
                    ),
                    axis=1,
                )
                order = choices[np.argsort(-area, kind="stable")]
                _, first = np.unique(tri_patches[order], return_index=True)
                keep = order[first]
                kept_vertices = triangles[keep] if remap is None else tracker.tris[triangle_ids[keep]]
                pins = np.union1d(pins, kept_vertices.ravel())
                continue
            edges, pairs = panel_edges(proxy, patch, open_half=(mirror_axis is not None or approved is not None))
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
                0.30 + 0.07 * attempt,
                f"Building shared panel rows (pass {attempt + 1})",
            )
            fitted = fit_borders(xyz, tri, edges, pairs, curves, pitch, fixed)
            if mirror_axis is not None:
                # Decimation may place a free cage vertex across the cut.
                # Bring it back before its incident quads acquire their winding.
                signed = side * fitted[:, mirror_axis]
                crossed = (signed < 0) & ~fixed
                fitted[crossed, mirror_axis] = side * np.maximum(
                    -signed[crossed], 0.01 * pitch
                )
                fitted = mirror_rows.space_inboard(
                    fitted,
                    tri,
                    rim,
                    fixed,
                    edges,
                    parents,
                    tracker,
                    pitch,
                    mirror_axis,
                    side,
                )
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
            row_diagonals = None
            if mirror_axis is not None:
                adjusted = mirror_rows.rebuild_strip(proxy, parents, pitch, signature)
                if adjusted is not None:
                    bpy.data.meshes.remove(proxy)
                    proxy, parents, row_diagonals = adjusted
            out = detail.build(
                proxy,
                target,
                split_long=False,
                region_rows=True,
                panel_parents=parents,
                preferred_diagonals=row_diagonals,
            )
            count = len(out.polygons)
            print(
                f"B-remesh panel cage: {len(proxy.polygons):,} triangles, {count:,} quads",
                flush=True,
            )
            if abs(count - target) > max(2, 0.025 * target):
                old_budget = budget
                if approved is None and len(proxy.polygons) > 1.05 * budget and count > target:
                    pins = pins[::2]
                budget = max(4, round(budget * target / count))
                if budget == old_budget or attempt == passes - 1:
                    raise ValueError(
                        f"The shared panel cage needs {count:,} quads at this resolution."
                    )
                continue
            progress.report(0.72, "Fitting panel rows to the input surface")
            try:
                finish(source, owner, out, tracker, explicit, regions, signature, pitch, mirror_axis)
            except surface.FoldedQuads as exc:
                if approved is None or attempt == passes - 1 or fold_retries >= 2:
                    raise
                # Keep more of the source triangles underneath the folded row on the next pass.
                out_cells = values(out.loops, "vertex_index", np.int32).reshape(-1, 4)
                neighborhood = np.isin(out_cells, out_cells[exc.faces]).any(axis=1)
                seed_ids = values(out.attributes[PARENT].data, "value", np.int32)[neighborhood]
                pins = np.union1d(pins, triangles[np.isin(triangle_ids, seed_ids)].ravel())
                budget += max(1, round(.005 * budget))
                fold_retries += 1
                print(f"B-remesh refining the cage around {len(exc.faces):,} folded quads", flush=True)
                continue
            if approved is not None:
                retained = np.unique(values(out.attributes[".sculpt_face_set"].data, "value", np.int32))
                expected = np.unique(regions[tracker.polygons[triangle_ids]])
                if not np.array_equal(retained, expected):
                    raise ValueError("A face set disappeared while building panel rows. Increase Quad Count.")
                cleaned = np.setdiff1d(np.unique(regions), retained)
                note = (f". {len(cleaned):,} IDs existed only on redundant or dangling source faces"
                        if len(cleaned) else "")
                out["b_remesh_loop_result"] = f"Applied panel borders. {len(retained):,} face sets retained{note}"
            else:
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


def mirror_anchors(xyz, edges, contacts, pitch):
    # A plane cut can cross hundreds of tiny triangles along a straight
    # panel. Only anchor enough of its original profile for the coarse cage.
    _, paths = curve_paths(edges, np.zeros(len(edges), np.int8), set(contacts))
    pins = []
    for path, _ in paths:
        vertices = np.asarray(path)
        keep = curve_samples(xyz[vertices].astype(float), path[0] == path[-1],
                             0.15 * pitch, 2.5 * pitch)
        pins.extend(vertices[keep])
    return np.unique(np.asarray(pins, dtype=np.int32))


def simplify_rim(xyz, triangles, boundary, anchors):
    """Collapse along each cut only, retaining triangle IDs for surface transfer."""
    faces = triangles.copy()
    neighbors = {}
    for a, b in boundary:
        neighbors.setdefault(a, set()).add(b)
        neighbors.setdefault(b, set()).add(a)
    rings = {v: set() for v in neighbors}
    for f in np.flatnonzero(np.isin(faces, boundary).any(axis=1)):
        for v in faces[f]:
            if v in rings:
                rings[v].add(f)
    fixed = set(anchors)
    survivor = np.arange(len(xyz), dtype=np.int32)
    alive = np.ones(len(faces), dtype=bool)

    def candidate(a, b):
        return (float(np.linalg.norm(xyz[a] - xyz[b])), min(a, b), max(a, b))

    queue = [candidate(a, b) for a, b in boundary]
    heapify(queue)
    while queue:
        _, a, b = heappop(queue)
        if a not in rings or b not in rings or (a in fixed and b in fixed):
            continue
        if len(neighbors[a]) != 2 or len(neighbors[b]) != 2 or neighbors[a] & neighbors[b]:
            continue  # Keep at least three vertices per independent boundary loop.
        common = rings[a] & rings[b]
        if len(common) != 1:
            continue
        # The link condition prevents merging separate sheets or pinching a loop.
        near_a = set(faces[list(rings[a])].ravel())
        near_b = set(faces[list(rings[b])].ravel())
        deleted = next(iter(common))
        if (near_a & near_b) != set(faces[deleted]):
            continue
        for drop, keep in ((a, b), (b, a)):
            if drop in fixed:
                continue
            changed = list(rings[drop] - common)
            old = faces[changed]
            new = np.where(old == drop, keep, old)
            p, q = xyz[old], xyz[new]
            n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
            m = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
            if np.any(np.einsum("ij,ij->i", m, n) <= 0):
                continue
            other = (neighbors.pop(drop) - {keep}).pop()
            neighbors[other].remove(drop)
            neighbors[other].add(keep)
            neighbors[keep].remove(drop)
            neighbors[keep].add(other)
            for v in faces[deleted]:
                if v in rings:
                    rings[v].discard(deleted)
            faces[changed] = new
            alive[deleted] = False
            rings[keep].update(changed)
            del rings[drop]
            survivor[drop] = keep
            heappush(queue, candidate(keep, other))
            break
    while np.any(survivor != survivor[survivor]):
        survivor = survivor[survivor]
    return faces[alive], np.flatnonzero(alive).astype(np.int32), survivor


def rim_edges(mesh):
    uses = np.bincount(
        values(mesh.loops, "edge_index", np.int32), minlength=len(mesh.edges)
    )
    return values(mesh.edges, "vertices", np.int32, 2)[uses == 1]


def mirror_rim(mesh):
    return np.unique(rim_edges(mesh))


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
        planner.improve_stretched(mesh, tracker, seeds, fixed_boundary=True, mirror_axis=mirror_axis)
        xyz = values(mesh.vertices, "co", np.float32, 3)
    nearest, seeds = tracker.walk(xyz, seeds)
    distance = np.linalg.norm(nearest - xyz, axis=1) / pitch
    miss = distance.max()
    # The local fit can move a vertex by at most one pitch. The same
    # 0.75-pitch acceptance test still applies to the refitted surface.
    if 0.75 < miss <= 1.75:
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

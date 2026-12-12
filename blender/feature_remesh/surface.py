"""General surface quadrangulation for Blender's direct remesh operator."""

import ctypes
from collections import Counter
from math import sqrt
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from . import detail, guided, planner, progress
from .bridge import GUIDE
from .charts import region_labels, sample_surface
from .regions import fit_regions
from .patch_layout import relax_surface
from .surface_worker import transfer_features


def proxy_budget(target):
    return max(24_000, 8 * target)


def triangle_count(mesh):
    return len(mesh.loops) - 2 * len(mesh.polygons)


def mesh_values(collection, name, dtype, width=1):
    values = np.empty(len(collection) * width, dtype=dtype)
    collection.foreach_get(name, values)
    return values.reshape(-1, width) if width > 1 else values


def normalized_frame(mesh, axes):
    xyz = mesh_values(mesh.vertices, "co", np.float32, 3)
    if not np.isfinite(xyz).all():
        raise ValueError("The input has non-finite vertex coordinates.")
    lo, hi = xyz.min(axis=0).astype(float), xyz.max(axis=0).astype(float)
    span = max(hi - lo)
    if span <= 0:
        raise ValueError("The input surface has zero extent.")
    center = (lo + hi) / 2
    center[list(axes)] = 0
    # Blender's manifold check rejects edges shorter than a fixed local-space
    # tolerance. Normalize the working copy so unit choice cannot trigger it.
    return Matrix.Scale(256 / span, 4) @ Matrix.Translation(-Vector(center))


class NonManifoldVertices(ValueError):
    def __init__(self, count, faces):
        super().__init__(f"The surface has {count:,} loose or non-manifold vertices.")
        self.faces = faces


def topology(mesh, *, clean=False):
    """Compare shell topology by Euler characteristic and boundary loop count."""
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        if clean:
            loose = [vertex for vertex in bm.verts if not vertex.link_faces]
            wires = [edge for edge in bm.edges if edge.is_wire]
            if loose:
                bmesh.ops.delete(bm, geom=loose, context="VERTS")
            if any(edge.is_valid for edge in wires):
                bmesh.ops.delete(
                    bm, geom=[edge for edge in wires if edge.is_valid], context="EDGES"
                )
            short = [edge for edge in bm.edges if edge.calc_length() <= 0.0002]
            if short:
                bmesh.ops.dissolve_degenerate(bm, dist=0.0002, edges=short)
            needs_winding = any(
                edge.is_manifold and not edge.is_contiguous for edge in bm.edges
            )
            if needs_winding:
                bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
            if loose or wires or short or needs_winding:
                bm.to_mesh(mesh)
        if not bm.faces:
            raise ValueError("The surface contains no faces after cleanup.")
        invalid = [vertex for vertex in bm.verts if (
            not vertex.link_faces
            or not (vertex.is_manifold or vertex.is_boundary)
            or (vertex.is_boundary and sum(edge.is_boundary for edge in vertex.link_edges) != 2)
        )]
        if invalid:
            bm.faces.index_update()
            raise NonManifoldVertices(len(invalid), sorted({f.index for v in invalid for f in v.link_faces}))
        if any(
            not (edge.is_boundary or edge.is_contiguous) for edge in bm.edges
        ):
            raise ValueError("The surface has non-manifold edges or inconsistent winding.")
        remaining = set(bm.verts)
        shells = Counter()
        while remaining:
            root = remaining.pop()
            stack = [root]
            vertices = edges = faces = 0
            boundary = set()
            while stack:
                vertex = stack.pop()
                vertices += 1
                edges += len(vertex.link_edges)
                faces += sum(face.verts[0] == vertex for face in vertex.link_faces)
                if vertex.is_boundary:
                    boundary.add(vertex)
                for edge in vertex.link_edges:
                    neighbor = edge.other_vert(vertex)
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        stack.append(neighbor)
            loops = 0
            while boundary:
                loops += 1
                stack = [boundary.pop()]
                while stack:
                    vertex = stack.pop()
                    for edge in vertex.link_edges:
                        neighbor = edge.other_vert(vertex)
                        if edge.is_boundary and neighbor in boundary:
                            boundary.remove(neighbor)
                            stack.append(neighbor)
            shells[(vertices - edges // 2 + faces, loops)] += 1
        return shells
    finally:
        bm.free()


def region_border_mask(mesh, name):
    attr = mesh.attributes.get(name)
    if attr is None:
        return None
    regions = mesh_values(attr.data, "value", np.int32)
    if not len(regions) or np.ptp(regions) == 0:
        return None
    corners = mesh_values(mesh.loops, "edge_index", np.int32)
    labels = np.repeat(regions, mesh_values(mesh.polygons, "loop_total", np.int32))
    lo = np.full(len(mesh.edges), np.iinfo(np.int32).max, np.int32)
    hi = np.full(len(mesh.edges), np.iinfo(np.int32).min, np.int32)
    np.minimum.at(lo, corners, labels)
    np.maximum.at(hi, corners, labels)
    return lo < hi


def source_edge_marks(mesh, split_normals, region_layers=()):
    """Classify the original edges before cage simplification."""
    seam = mesh_values(mesh.edges, "use_seam", np.bool_)
    sharp = mesh_values(mesh.edges, "use_edge_sharp", np.bool_)
    crease = mesh.attributes.get("crease_edge")
    guide = mesh.attributes.get(GUIDE)
    weights = mesh_values(crease.data, "value", np.float32) if crease else None
    guides = mesh_values(guide.data, "value", np.bool_) if guide else None
    bevel = mesh.attributes.get("bevel_weight_edge")
    bevels = mesh_values(bevel.data, "value", np.float32) if bevel else None
    marked = seam | sharp
    if bevels is not None:
        marked |= bevels != 0
    if weights is not None:
        marked |= weights > 0
    if guides is not None:
        marked |= guides
    if split_normals:
        # Compare corner normals at both endpoints, in edge order.
        vertices = mesh_values(mesh.edges, "vertices", np.int32, 2)
        corner_vertex = mesh_values(mesh.loops, "vertex_index", np.int32)
        corner_edge = mesh_values(mesh.loops, "edge_index", np.int32)
        normals = mesh_values(mesh.corner_normals, "vector", np.float32, 3)
        next_loop = np.arange(1, len(corner_vertex) + 1, dtype=np.int32)
        starts = mesh_values(mesh.polygons, "loop_start", np.int32)
        next_loop[np.r_[starts[1:], len(next_loop)] - 1] = starts
        forward = corner_vertex == vertices[corner_edge, 0]
        corners = np.arange(len(corner_edge), dtype=np.int32)
        a = np.full(len(mesh.edges), -1, dtype=np.int32)
        b = a.copy()
        a[corner_edge[forward]] = corners[forward]
        b[corner_edge[~forward]] = corners[~forward]
        shared = (a >= 0) & (b >= 0)
        left, right = a[shared], b[shared]
        sharp[shared] |= (
            (np.sum((normals[left] - normals[next_loop[right]]) ** 2, axis=1) > 1e-8)
            | (np.sum((normals[right] - normals[next_loop[left]]) ** 2, axis=1) > 1e-8)
        )
        marked |= sharp
    # A painted border can be the only constraint on a smooth sculpt.
    explicit_marks = marked.any()
    for name in region_layers:
        border = region_border_mask(mesh, name)
        if border is not None:
            marked |= border
    channels = {"use_seam": seam, "use_edge_sharp": sharp, "crease_edge": weights,
                "bevel_weight_edge": bevels, GUIDE: guides}
    return marked, channels, explicit_marks


def edge_marks(mesh, split_normals, region_layers=()):
    from .marked import EdgeMarks
    marked, channels, explicit_marks = source_edge_marks(mesh, split_normals, region_layers)
    ids = np.flatnonzero(marked)
    if not len(ids):
        return None
    return EdgeMarks(
        mesh, ids, channels,
        region_layers=() if explicit_marks else tuple(region_layers),
    )


def indexed_topology(mesh, library, *, source=False):
    corner_edges = mesh_values(mesh.loops, "edge_index", np.int32)
    edge_uses = np.bincount(corner_edges, minlength=len(mesh.edges))
    if np.any(edge_uses > 2) or np.any(edge_uses == 0):
        raise ValueError("Repair non-manifold or loose edges before remeshing this surface.")
    edge_uses = edge_uses.astype(np.uint8)
    edges = mesh_values(mesh.edges, "vertices", np.int32, 2)
    starts = mesh_values(mesh.polygons, "loop_start", np.int32)
    return array_topology(library, len(mesh.vertices), edges, edge_uses, corner_edges, starts, source)


def array_topology(library, vertex_count, edges, edge_uses, corner_edges, starts, source):
    shells = np.empty((vertex_count, 2), dtype=np.int32)
    vertex_shells = np.empty(vertex_count, dtype=np.int32)
    find_shells = library.bremesh_surface_topology
    find_shells.argtypes = (
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    )
    find_shells.restype = ctypes.c_int
    count = find_shells(
        vertex_count, edges.ctypes.data, edge_uses.ctypes.data, len(edges),
        corner_edges.ctypes.data, starts.ctypes.data, len(starts), shells.ctypes.data,
        vertex_shells.ctypes.data,
    )
    if count < 0:
        raise ValueError("Could not trace the surface's connected shells and open boundaries.")
    face_shells = vertex_shells[edges[corner_edges[starts], 0]] if source and count > 1 else None
    return Counter(map(tuple, shells[:count].tolist())), vertex_shells, face_shells


def _triangle_sheets(face_count, order, starts, counts):
    """Connected components using only edges with exactly two incident faces."""
    first = starts[counts == 2]
    return connected_faces(face_count, order[first] // 3, order[first + 1] // 3)


def connected_faces(face_count, a, b):
    labels = np.arange(face_count, dtype=np.int32)
    while len(a):
        parent = np.arange(face_count, dtype=np.int32)
        np.minimum.at(parent, np.maximum(a, b), np.minimum(a, b))
        while True:
            roots = parent[parent]
            if np.array_equal(parent, roots):
                break
            parent = roots
        labels = parent[labels]
        a, b = parent[a], parent[b]
        pending = a != b
        a, b = a[pending], b[pending]
    return labels


def _separate_branch_edges(points, faces, original, source_ids, polygon, ids, counts):
    """Give each sheet its own midpoint along a multiply occupied edge."""
    from .planner import edge_keys

    order = np.argsort(ids.ravel(), kind="stable").astype(np.int32)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    sheets = _triangle_sheets(len(faces), order, starts, counts)
    new_points = []
    face_mids = {}
    for edge in np.flatnonzero(counts > 2):
        corners = order[starts[edge] : starts[edge] + counts[edge]]
        row, side = np.divmod(corners, 3)
        src = source_ids[row]
        a, b = faces[row, side], faces[row, (side + 1) % 3]
        xyz = points[faces[row]].astype(float)
        normals = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
        normals /= np.maximum(1e-30, np.linalg.norm(normals, axis=1, keepdims=True))
        keys = edge_keys(original[src, side], original[src, (side + 1) % 3])
        midpoint = (points[a[0]] + points[b[0]]) * 0.5
        partner = np.full(len(row), -1, dtype=int)

        def pair_identified(groups):
            # Polygon diagonals and original two-sided indexed edges have
            # explicit owners. Independent UV-split sheets can coincide here.
            _, group, size = np.unique(groups, return_inverse=True, return_counts=True)
            eligible = np.flatnonzero((size[group] == 2) & (partner < 0))
            eligible = eligible[np.argsort(group[eligible], kind="stable")]
            paired = np.flatnonzero(group[eligible[:-1]] == group[eligible[1:]])
            i, j = eligible[paired], eligible[paired + 1]
            partner[i], partner[j] = j, i

        pair_identified(polygon[src])
        pair_identified(keys)
        # At an authored branch, prefer the two sides already connected
        # around the edge, then the smoothest opposite-winding continuation.
        if len(row) <= 32:
            options = []
            for i in np.flatnonzero(partner < 0):
                for j in range(i):
                    if partner[j] >= 0 or a[i] != b[j]:
                        continue
                    same = sheets[row[i]] == sheets[row[j]]
                    alignment = float(normals[i] @ normals[j])
                    if same or alignment > 0.5:
                        options.append((int(same), alignment, i, j))
            for _, _, i, j in sorted(options, reverse=True):
                if partner[i] == partner[j] == -1:
                    partner[i], partner[j] = j, i
        for i, j in enumerate(partner):
            if 0 <= j < i:
                continue
            mid = len(points) + len(new_points)
            new_points.append(midpoint)
            face_mids.setdefault(row[i], {})[side[i]] = mid
            if j >= 0:
                face_mids.setdefault(row[j], {})[side[j]] = mid

    # Subdivide just the incident triangles. Keep an exact source edge key
    # for each child side so both halves inherit the original edge marks.
    kept = np.ones(len(faces), bool)
    children, sources, child_keys = [], [], []
    sentinel = np.iinfo(np.uint64).max
    for row, mids in face_mids.items():
        kept[row] = False
        center = len(points) + len(new_points)
        new_points.append(points[faces[row]].mean(axis=0))
        for k in range(3):
            a, b = faces[row, k], faces[row, (k + 1) % 3]
            src = original[source_ids[row]]
            key = edge_keys(src[k], src[(k + 1) % 3])
            segments = ((a, b),) if k not in mids else ((a, mids[k]), (mids[k], b))
            for u, v in segments:
                children.append((u, v, center))
                sources.append(source_ids[row])
                child_keys.append((key, sentinel, sentinel))
    return (
        np.vstack((points, np.asarray(new_points, dtype=points.dtype))),
        np.vstack((faces[kept], np.asarray(children, np.int32))),
        np.r_[source_ids[kept], sources],
        np.asarray(child_keys, np.uint64),
    )


def stitch_import(mesh, xyz, triangles, library, marks=None):
    return _stitched_surface(mesh, xyz, triangles, library, marks, 0)[:4]


def small_open_shell_pins(xyz, triangles, shells, boundary_vertices, budget):
    """Preserve under-budget open components and the footprint of small patches."""
    owner = shells[triangles[:, 0]]
    size = np.bincount(owner, minlength=len(xyz))
    open_roots = np.unique(shells[boundary_vertices])
    small = open_roots[size[open_roots] * float(budget) < 8 * len(triangles)]
    candidates = np.flatnonzero(np.isin(owner, small))
    if not len(candidates):
        return np.empty(0, dtype=np.int32)
    p = xyz[triangles[candidates]]
    area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    ordered = candidates[np.argsort(-area, kind="stable")]
    _, first = np.unique(owner[ordered], return_index=True)
    # Preserve already-coarse open patches as a unit. Reducing a three-by-three
    # quad patch to a single triangle can erase most of its surface area.
    coarse = candidates[size[owner[candidates]] <= 32]
    return np.unique(np.r_[triangles[ordered[first]].ravel(), triangles[coarse].ravel()])


def split_vertex_fans(library, triangles, edge_order):
    """Reindex triangle corners in place and return the original vertex of each new fan."""
    originals = np.empty(triangles.size, dtype=np.int32)
    split = library.bremesh_split_fans
    split.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
    split.restype = ctypes.c_int
    count = split(triangles.ctypes.data, triangles.size, edge_order.ctypes.data, originals.ctypes.data)
    if count <= 0:
        raise ValueError("Could not separate touching vertex fans.")
    return originals[:count]


def _stitched_surface(mesh, xyz, triangles, library, marks, budget, *, panel_map=None):
    # Importers commonly split one geometric vertex at UV or normal discontinuities.
    # Reassemble identical positions in the solver copy and keep the original
    # triangle/corner data for attribute sampling.
    points, mapping = np.unique(xyz, axis=0, return_inverse=True)
    mapping = mapping.reshape(-1)
    faces = np.ascontiguousarray(mapping[triangles], dtype=np.int32)
    valid = ~np.any(faces == np.roll(faces, 1, axis=1), axis=1)
    source_ids = np.flatnonzero(valid)
    faces = faces[valid]
    keys = np.ascontiguousarray(np.sort(faces, axis=1)).view("V12")
    _, unique = np.unique(keys, return_index=True)
    unique.sort()
    faces = faces[unique]
    source_ids = source_ids[unique]

    def edge_table(tris):
        other = np.roll(tris, -1, axis=1)
        keys = np.minimum(tris, other).astype(np.uint64) << 32
        keys |= np.maximum(tris, other).astype(np.uint64)
        return np.unique(keys.ravel(), return_inverse=True, return_counts=True)

    keys, ids, counts = edge_table(faces)
    incident = counts[ids.reshape(-1, 3)]
    # An isolated triangular flap has two free sides and shares its third
    # side with an existing two-sided surface. Only remove unambiguous flaps.
    flaps = (np.sum(incident == 1, axis=1) == 2) & (np.max(incident, axis=1) == 3)
    if np.any(flaps):
        rows = np.flatnonzero(flaps)
        sides = incident[rows].argmax(axis=1)
        branches = ids.reshape(-1, 3)[rows, sides]
        # Three independent leaves can meet on one edge. There is no
        # two-sided support to justify removing any of them in that case.
        _, inverse, multiplicity = np.unique(
            branches, return_inverse=True, return_counts=True
        )
        flaps[rows] = multiplicity[inverse.reshape(-1)] == 1
        if marks is not None and len(marks.pairs):
            # Keep the flap if it is the only source of a marked edge. A mark
            # on the supporting edge also needs its original indexed parent
            # when the adjacent sheets use different source vertex IDs.
            rows = np.flatnonzero(flaps)
            source = triangles[source_ids[rows]]
            sides = planner.edge_keys(source, np.roll(source, -1, axis=1))
            required = planner.edge_keys(*marks.pairs.T)
            matched = np.isin(sides, required)
            if np.any(matched):
                # Test only marked candidates to avoid keeping flaps whose
                # marks already survive on the two supporting triangles.
                candidates = np.unique(sides[matched])
                supported = np.zeros(len(candidates), bool)
                for start in range(0, len(faces), 131072):
                    chunk = slice(start, start + 131072)
                    remaining = triangles[source_ids[chunk][~flaps[chunk]]]
                    keys_on_surface = planner.edge_keys(remaining, np.roll(remaining, -1, axis=1))
                    supported |= np.isin(candidates, keys_on_surface)
                flaps[rows[np.isin(sides, candidates[~supported]).any(axis=1)]] = False
    if np.any(flaps):
        faces = faces[~flaps]
        source_ids = source_ids[~flaps]
        keys, ids, counts = edge_table(faces)
    child_keys = None
    original_point_count = len(points)
    retained_count = len(faces)
    polygon = mesh_values(mesh.loop_triangles, "polygon_index", np.int32)
    if np.any(counts > 2):
        print(
            f"B-remesh separating {np.count_nonzero(counts > 2):,} branching edges into sheets",
            flush=True,
        )
        points, faces, source_ids, child_keys = _separate_branch_edges(
            points, faces, triangles, source_ids, polygon, ids, counts
        )
    compact = np.ascontiguousarray(faces, dtype=np.uint32)
    if child_keys is not None:
        _, ids, _ = edge_table(compact)
    order = np.argsort(ids.ravel(), kind="stable").astype(np.int32)
    active = split_vertex_fans(library, compact, order)
    if marks is not None:
        marks.stitch(
            triangles,
            source_ids,
            compact,
            child_keys,
            points[active] if child_keys is not None else None,
        )
    keys, ids, counts = edge_table(compact)
    if np.any(counts > 2):
        raise ValueError(
            "Coincident vertices leave branching surface edges after stitching."
        )
    edges = np.column_stack((keys >> 32, keys & 0xFFFFFFFF)).astype(np.int32)
    signature, shells, _ = array_topology(
        library,
        len(active),
        edges,
        counts.astype(np.uint8),
        ids.astype(np.int32).ravel(),
        np.arange(0, compact.size, 3, dtype=np.int32),
        False,
    )
    face_shells = None
    pins = np.empty(0, dtype=np.int32)
    working_points = np.ascontiguousarray(points[active])
    if sum(signature.values()) > 1:
        labels = np.full(len(points), -1, dtype=np.int32)
        labels[active] = shells
        source_labels = labels[mapping[triangles]].max(axis=1)
        source_labels[source_ids] = shells[compact[:, 0]]
        face_shells = np.full(len(mesh.polygons), -1, dtype=np.int32)
        np.maximum.at(face_shells, polygon, source_labels)
        if budget and np.any(counts == 1):
            pins = small_open_shell_pins(working_points, compact, shells, edges[counts == 1, 0], budget)
    if panel_map is not None:
        keep = np.zeros(len(points), bool)
        keep[mapping[panel_map["anchors"]]] = True
        panel_map["anchors"] = np.flatnonzero(keep[active])
        panel_map["parents"] = source_ids.astype(np.int32)
    print(
        f"B-remesh stitched {len(xyz) - original_point_count:,} duplicate vertices, "
        f"removed {len(triangles) - retained_count:,} redundant or dangling triangles. Shells: {signature}",
        flush=True,
    )
    return (
        working_points,
        compact,
        signature,
        face_shells,
        pins,
        shells if (child_keys is not None or len(pins)) and face_shells is not None else None,
    )


def indexed_mesh(name, positions, faces):
    mesh = bpy.data.meshes.new(name)
    try:
        mesh.vertices.add(len(positions))
        mesh.vertices.foreach_set("co", np.ascontiguousarray(positions, dtype=np.float32).ravel())
        mesh.loops.add(faces.size)
        mesh.loops.foreach_set("vertex_index", np.ascontiguousarray(faces, dtype=np.int32).ravel())
        mesh.polygons.add(len(faces))
        mesh.polygons.foreach_set("loop_start", np.arange(0, faces.size, faces.shape[1], dtype=np.int32))
        mesh.update(calc_edges=True)
        return mesh
    except Exception:
        bpy.data.meshes.remove(mesh)
        raise


SHELL_ANCHOR = ".b_remesh_shell_anchor"


def manifold_proxy(xyz, indices, budget, marks=None, mirror_check=None, pins=(), shells=None,
                   *, triangle_parents=None):
    base = indexed_mesh("Stitched working surface", xyz, indices)
    obj = bpy.data.objects.new("B-remesh decimation", base)
    try:
        if triangle_parents is not None:
            layer = base.attributes.new(".b_remesh_panel_parent", "INT", "FACE")
            layer.data.foreach_set("value", triangle_parents)
        if shells is not None:
            layer = base.attributes.new(SHELL_ANCHOR, "INT", "POINT")
            layer.data.foreach_set("value", shells + 1)
        reference = mirror_check(base) if mirror_check else None
        bpy.context.collection.objects.link(obj)
        modifier = obj.modifiers.new("Preserve surface connectivity", "DECIMATE")
        if marks is not None:
            from .marked import write_labels
            write_labels(base, marks.pairs, marks.labels)
        if marks is not None or len(pins):
            free = np.ones(len(xyz),np.bool_)
            if marks is not None:
                free[marks.pairs] = False
            if len(pins):
                free[pins] = False
            group = obj.vertex_groups.new(name="Movable vertices")
            for start in range(0,len(free),131072):
                movable = np.flatnonzero(free[start:start+131072])+start
                if len(movable):
                    group.add(movable.tolist(),1.0,"REPLACE")
            modifier.vertex_group = group.name
            modifier.vertex_group_factor = 1000.0
        modifier.ratio = min(1., budget / len(indices))
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        return bpy.data.meshes.new_from_object(evaluated), reference
    finally:
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(base)


def multiple_handles(signature):
    return any(2 - euler - borders >= 4 for euler, borders in signature)


def coarsened_grid_proxy(mesh, target, library):
    """Recover up to two quad subdivision levels before the final edge collapses."""
    coarsen = getattr(library, "bremesh_coarsen_quads", None)
    if coarsen is None or np.any(mesh_values(mesh.polygons, "loop_total", np.int32) != 4):
        return None
    signature, _, face_shells = indexed_topology(mesh, library, source=True)
    if multiple_handles(signature):
        return None
    if face_shells is not None:
        _, sizes = np.unique(face_shells, return_counts=True)
        if sizes.min() * float(target) < 64 * len(face_shells):
            return None
    coarsen.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_void_p)
    coarsen.restype = ctypes.c_int
    grid = mesh
    try:
        for _ in range(2):
            faces = len(grid.polygons)
            if faces % 4 or faces < target:
                break
            xyz = mesh_values(grid.vertices, "co", np.float32, 3)
            corners = mesh_values(grid.loops, "vertex_index", np.int32)
            edges = mesh_values(grid.loops, "edge_index", np.int32)
            quads = np.empty((faces // 4, 4), dtype=np.int32)
            if not coarsen(xyz.ctypes.data, len(xyz), corners.ctypes.data, edges.ctypes.data,
                           len(grid.edges), faces, quads.ctypes.data):
                break
            vertices, compact = np.unique(quads, return_inverse=True)
            coarse = indexed_mesh("Coarsened quad grid", xyz[vertices], compact.reshape(-1, 4))
            if grid != mesh:
                bpy.data.meshes.remove(grid)
            grid = coarse
        if grid == mesh:
            return None
        grid.calc_loop_triangles()
        triangles = mesh_values(grid.loop_triangles, "vertices", np.uint32, 3)
        xyz = mesh_values(grid.vertices, "co", np.float32, 3)
        return xyz, triangles, signature, face_shells
    finally:
        if grid != mesh:
            bpy.data.meshes.remove(grid)


def simplify_triangles(library, indices, xyz, budget, error):
    reduce_surface = library.bremesh_simplify_surface
    reduce_surface.argtypes = (
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_size_t, ctypes.c_float,
    )
    reduce_surface.restype = ctypes.c_size_t
    count = reduce_surface(
        indices.ctypes.data, indices.size, xyz.ctypes.data, len(xyz), 3 * budget, error
    )
    if not count:
        raise ValueError("The surface could not be simplified.")
    return indices.ravel()[:count].reshape(-1, 3)


def simplify_region_borders(mesh, indices, xyz, marks, budget, library):
    # Split vertex indices by region without moving their positions. The
    # simplifier then collapses matching sides of a seam together. This lets
    # dense painted curves lose redundant samples before fixing the cage.
    layers = [
        mesh_values(attr.data, "value", np.int32)
        for name in marks.region_layers
        if (attr := mesh.attributes.get(name)) is not None
    ]
    region_values, regions = np.unique(np.column_stack(layers), axis=0, return_inverse=True)
    faces = mesh_values(mesh.loop_triangles, "polygon_index", np.int32)
    corners = (regions[faces].astype(np.uint64)[:, None] << 32) | indices
    wedges, split = np.unique(corners, return_inverse=True)
    source = (wedges & 0xffffffff).astype(np.uint32)
    tri = simplify_triangles(library, split.reshape(-1, 3).astype(np.uint32),
                             xyz[source], budget, 0.001)
    labels = wedges[tri[:, 0]] >> 32
    if len(np.unique(labels)) != len(region_values):
        raise ValueError("Simplification removed a painted region. Increase Quad Count.")
    retained, compact = np.unique(source[tri], return_inverse=True)
    points = xyz[retained]
    compact = compact.reshape(-1, 3).astype(np.uint32)
    edges, ids = planner.edge_table(compact)
    lo = np.full(len(edges), labels.max(), labels.dtype)
    hi = np.zeros(len(edges), labels.dtype)
    np.minimum.at(lo, ids, labels[:, None])
    np.maximum.at(hi, ids, labels[:, None])
    pairs = edges[lo != hi]
    if not len(pairs):
        raise ValueError("Simplification removed the painted borders. Increase Quad Count.")
    marks.pairs = pairs
    marks.source_xyz = points[pairs]
    marks.labels = np.arange(1, len(pairs) + 1, dtype=np.int32)
    marks.channels = {}
    return points, compact


def simplify(mesh, budget, library, *, complex_budget=None, preserve_connectivity=False, marks=None, mirror_check=None):
    progress.report(0.16, f"Simplifying {triangle_count(mesh):,} input triangles for the solve")
    mesh.calc_loop_triangles()
    indices = mesh_values(mesh.loop_triangles, "vertices", np.uint32, 3)
    xyz = mesh_values(mesh.vertices, "co", np.float32, 3)
    stitched = False
    pins = ()
    shells = None
    try:
        original_topology, indexed_shells, face_shells = indexed_topology(mesh, library, source=True)
    except ValueError:
        xyz, indices, original_topology, face_shells, pins, shells = _stitched_surface(
            mesh, xyz, indices, library, marks, budget)
        stitched = True
    if complex_budget and multiple_handles(original_topology):
        budget = complex_budget
    if not stitched:
        if face_shells is not None and any(b for _, b in original_topology):
            uses = np.bincount(mesh_values(mesh.loops, "edge_index", np.int32), minlength=len(mesh.edges))
            edges = mesh_values(mesh.edges, "vertices", np.int32, 2)
            pins = small_open_shell_pins(xyz, indices, indexed_shells, edges[uses == 1, 0], budget)
            if len(pins):
                shells = indexed_shells
        if marks is not None:
            from .marked import separate_diagonals
            if (marks.region_layers and not hasattr(marks, "axis") and face_shells is None
                    and len(marks.pairs) > budget // 2):
                xyz, indices = simplify_region_borders(mesh, indices, xyz, marks, budget, library)
            else:
                xyz, indices, shells = separate_diagonals(mesh, xyz, indices, shells)
    if marks is not None or stitched or len(pins) or preserve_connectivity or multiple_handles(original_topology):
        proxy, reference = manifold_proxy(xyz, indices, budget, marks,
                                         None if any(b for _, b in original_topology) else mirror_check,
                                         pins, shells)
        return proxy, original_topology, face_shells, reference
    simplified = simplify_triangles(library, indices, xyz, budget, 0.002)
    if len(simplified) > 2 * budget:
        raise ValueError(
            "The surface cannot reach the solver budget within the geometry error limit. "
            "Increase Quad Count for this mesh."
        )
    vertices, remapped = np.unique(simplified, return_inverse=True)
    proxy = bpy.data.meshes.new("B-remesh solver mesh")
    try:
        proxy.from_pydata(xyz[vertices].tolist(), [], remapped.reshape(-1, 3).tolist())
    except Exception:
        bpy.data.meshes.remove(proxy)
        raise
    return proxy, original_topology, face_shells, None


def anchored_shells(mesh, component):
    """Propagate the surviving source vertex labels over each output shell."""
    anchor = mesh.attributes.get(SHELL_ANCHOR)
    if anchor is None:
        return None
    seeds = mesh_values(anchor.data, "value", np.int32)
    roots = np.zeros(len(seeds), np.int32)
    np.maximum.at(roots, component, seeds)
    known = seeds != 0
    matches = roots[component]
    if (matches == 0).any() or not np.array_equal(matches[known], seeds[known]):
        raise ValueError("A cage shell lost its stitched source identity.")
    if len(np.unique(matches)) != len(np.unique(component)):
        raise ValueError("Multiple cage shells inherited the same source identity.")
    return matches - 1


def match_shells(face_shells, vertex_shells, hits, *, allow_shared=False):
    neighbors = [face_shells[face] for _, _, face, _ in hits]
    totals = Counter(vertex_shells)
    votes = Counter(zip(vertex_shells, neighbors))
    matches, assigned = {}, set()
    for (output, source), _ in sorted(
        votes.items(), key=lambda pair: pair[1] / totals[pair[0][0]], reverse=True
    ):
        if output not in matches and (allow_shared or source not in assigned):
            matches[output] = source
            assigned.add(source)
    if len(matches) != len(totals):
        raise ValueError("The remesher could not match each output shell to the input surface.")
    return np.fromiter(
        (matches[shell] for shell in vertex_shells), dtype=np.int32, count=len(vertex_shells)
    )


def nearest_on_shell(tree, point, distance, face_shells, shell, spacing):
    limit = spacing * 1.25
    radius = min(limit, max(2 * distance, spacing * 0.04))
    while True:
        matches = (
            hit for hit in tree.find_nearest_range(point, radius)
            if face_shells[hit[2]] == shell
        )
        corrected = min(matches, key=lambda hit: hit[3], default=None)
        if corrected is not None:
            return corrected
        if radius >= limit:
            raise ValueError("A quad corner drifted away from its input shell.")
        radius = min(limit, 2 * radius)


def project_geometry(tree, result, spacing, face_shells=None, vertex_shells=None, *, backtrack=False):
    xyz = mesh_values(result.vertices, "co", np.float32, 3)
    projected = xyz.copy()
    normals = mesh_values(result.vertices, "normal", np.float32, 3)
    needs_projection = np.zeros(len(xyz), dtype=bool)
    limit = spacing * 1.25
    hits = [tree.find_nearest(point, limit) for point in xyz]
    if any(hit is None for hit, _, _, _ in hits):
        raise ValueError("A quad corner landed too far from the input surface.")
    matches = None
    if face_shells is not None:
        matches = anchored_shells(result, vertex_shells)
        if matches is None:
            matches = match_shells(face_shells, vertex_shells, hits)
    for index, (hit, direction, face, distance) in enumerate(hits):
        crossed_shell = matches is not None and face_shells[face] != matches[index]
        if crossed_shell:
            hit, direction, _, distance = nearest_on_shell(
                tree, xyz[index], distance, face_shells, matches[index], spacing
            )
        if direction.dot(normals[index]) > 0.2:
            projected[index] = hit
        needs_projection[index] = crossed_shell or distance > spacing * 0.75
    quads = mesh_values(result.loops, "vertex_index", np.int32).reshape(-1, 4)
    # Block moves that would turn a corner over, including jumps between
    # nearby surface sheets. Recheck after reverting adjacent corners.
    before = xyz[quads]
    original_normals = np.cross(
        np.roll(before, -1, axis=1) - before, np.roll(before, 1, axis=1) - before
    )
    for attempt in range(12 if backtrack else 4):
        after = projected[quads]
        moved_normals = np.cross(
            np.roll(after, -1, axis=1) - after, np.roll(after, 1, axis=1) - after
        )
        folded = np.any(np.sum(original_normals * moved_normals, axis=2) <= 0, axis=1)
        folded &= np.any(after != before, axis=(1, 2))
        if not np.any(folded):
            break
        vertices = quads[folded]
        if backtrack and attempt < 6:
            projected[vertices] = (xyz[vertices] + projected[vertices]) * .5
        else:
            projected[vertices] = xyz[vertices]
    else:
        projected = xyz
    # Refined grids have another source-projected relaxation pass followed by
    # distance and shell validation. Other candidates finish projection here.
    if not backtrack and np.any(np.all(projected[needs_projection] == xyz[needs_projection], axis=1)):
        raise ValueError("The quad layout could not be fitted back to the input surface.")
    result.vertices.foreach_set("co", projected.ravel())
    result.update()
    return matches


def source_sampler(tree, face_shells, matches, spacing):
    def hit(point, vertex):
        result = tree.find_nearest(point)
        if matches is not None and face_shells[result[2]] != matches[vertex]:
            return nearest_on_shell(tree, point, result[3], face_shells, matches[vertex], spacing)
        return result
    return hit


class FoldedQuads(ValueError):
    def __init__(self, faces):
        self.faces = faces
        super().__init__(f"The field layout retains {len(faces)} folded quads.")


def repair_geometry(mesh, source, source_hit):
    quads = mesh_values(mesh.loops, "vertex_index", np.int32).reshape(-1, 4)
    def folded_faces():
        corners = mesh_values(mesh.vertices, "co", np.float32, 3)[quads]
        edges = np.roll(corners, -1, axis=1) - corners
        turns = np.cross(np.roll(edges, 1, axis=1), edges)
        return np.flatnonzero(((turns * turns.sum(axis=1, keepdims=True)).sum(axis=2) <= 0).any(axis=1))

    if not len(folded_faces()):
        return False
    edge_uses = np.bincount(mesh_values(mesh.loops, "edge_index", np.int32), minlength=len(mesh.edges))
    protected = (edge_uses != 2) | mesh_values(mesh.edges, "use_seam", np.bool_)
    protected |= mesh_values(mesh.edges, "use_edge_sharp", np.bool_)
    for name in (GUIDE, "crease_edge","bevel_weight_edge",".b_remesh_mark_parent"):
        layer = mesh.attributes.get(name)
        if layer is not None:
            dtype = {"BOOLEAN":np.bool_,"INT":np.int32,"FLOAT":np.float32}[layer.data_type]
            protected |= mesh_values(layer.data, "value", dtype) != 0
    pinned = mesh_values(mesh.edges, "vertices", np.int32, 2)[protected].ravel()
    relax_surface(mesh, source, repair_only=True, project_hit=source_hit,
                  pinned_vertices=pinned, keep_regions=False)
    folded = folded_faces()
    if len(folded):
        raise FoldedQuads(folded)
    return True


def sample_regions(original, result, source_hit, tracked=None, mirror_source=None):
    # Sample discrete regions from the full sculpt. The solver's interpolated
    # attributes come from the working mesh, whose small regions can dissolve.
    layers = [
        layer for name in ("material_index", ".sculpt_face_set")
        if (layer := original.attributes.get(name)) is not None and layer.domain == "FACE"
    ]
    if layers and tracked is not None:
        tracker, triangles = tracked
        cells = mesh_values(result.loops,"vertex_index",np.int32).reshape(-1,4)
        centers = mesh_values(result.polygons,"center",np.float32,3)
        if mirror_source is not None:
            axis, side = mirror_source
            centers[:, axis] = side * np.abs(centers[:, axis])
        _, sampled = tracker.walk(centers, triangles[cells])
        ids = tracker.polygons[sampled]
    elif layers:
        ids = np.fromiter(
            (source_hit(face.center, face.vertices[0])[2] for face in result.polygons), dtype=np.int32,
            count=len(result.polygons),
        )
    for layer in layers:
        name = layer.name
        sampled = result.attributes.get(name) or result.attributes.new(name, "INT", "FACE")
        values = mesh_values(layer.data, "value", np.int32)
        sampled.data.foreach_set("value", values[ids])


class OpenSymmetryBoundary(ValueError):
    pass


class GridRefinementFailed(ValueError):
    pass


def has_regions(mesh, options):
    for name in (".sculpt_face_set", "material_index"):
        layer = mesh.attributes.get(name)
        if layer and (name != "material_index" or options.materials):
            if np.ptp(mesh_values(layer.data, "value", np.int32)):
                return True
    return False


def contour_requested(mesh, options, target):
    return (getattr(options, "follow_contours", False) and options.plan_rows
            and options.adapt_count and options.hard_edges and target >= 1024
            and (triangle_count(mesh) > 2*target or
                 (sum(getattr(options,"symmetry_"+axis) for axis in "xyz") == 1 and len(mesh.polygons) >= target*.5)))


def route_small_contour(mesh, options, target):
    # Dense inputs already enter remesh_surface. Keep existing artist and
    # protected-boundary workflows for smaller meshes with those constraints.
    return (contour_requested(mesh, options, target)
            and sum(getattr(options,"symmetry_"+axis) for axis in "xyz") <= 1
            and not options.vertex_color and not getattr(options,"flow_lines",())
            and not guided.has_flow_guides(mesh) and not has_regions(mesh, options)
            )


def remesh_surface(context, owner, mesh, options, target, engine, *, soft_face_sets=False):
    axes = tuple(i for i, axis in enumerate("xyz") if getattr(options, f"symmetry_{axis}"))
    features = []
    has_guides = bool(getattr(options, "flow_lines", ())) or guided.has_flow_guides(mesh)
    regions = has_regions(mesh, options)
    fixed_rows = len(axes)<=1 and options.plan_rows and not (options.vertex_color or has_guides)
    layers = []
    if fixed_rows and regions:
        if not soft_face_sets:
            layers.append(".sculpt_face_set")
        if options.materials:
            layers.append("material_index")
    marks = edge_marks(mesh,options.normals,layers)
    unconstrained = not axes and marks is None and (not regions or soft_face_sets)
    local_grid_allowed = unconstrained and not has_guides and not options.vertex_color
    use_detail = local_grid_allowed and target >= 65536 and triangle_count(mesh) > 2*target
    explicit = has_guides and options.guide_strength > 0 and target >= 256
    args = (
        context,
        owner,
        mesh,
        options,
        target,
        engine,
        axes,
        features,
        local_grid_allowed,
        soft_face_sets,
    )
    if soft_face_sets and local_grid_allowed and target >= 65536:
        try:
            return _remesh_surface(*args, True, refine=True)
        except (ValueError, RuntimeError) as exc:
            print(f"B-remesh dense face-set grid declined: {exc}", flush=True)
    if marks is not None:
        if fixed_rows:
            if axes:
                marks.prepare_symmetry(
                    mesh,
                    axes[0],
                    copy_one_side=getattr(options, "mirror_one_side", False),
                    source_side=getattr(options, "mirror_side", 0),
                )
                if not len(marks.pairs):
                    return _remesh_surface(*args, True, refine=True, patches=True,
                                           contours=options.hard_edges and options.follow_contours,
                                           mirror=True)
            if (
                (axes or not marks.region_layers)
                and len(marks.pairs) > 4 * target
                and len(np.unique(marks.source_xyz.reshape(-1, 3), axis=0)) > 4 * target
            ):
                raise ValueError(
                    "The marked network has more fixed vertices than the requested quads can contain. Increase Quad Count or mark fewer edges."
                )
            try:
                return _remesh_surface(*args, True, refine=True, patches=True,
                                       contours=options.hard_edges and options.follow_contours,
                                       mirror=bool(axes), marks=marks)
            except planner.CageFitError:
                if axes or not marks.region_layers:
                    raise
                # Fixed paint samples can consume most of the coarse triangle
                # budget. Give the proxy one triangle per planned cage quad.
                # Border simplification can reindex marks, so start from source.
                progress.report(0.15, "Refining the cage around fixed region borders")
                return _remesh_surface(*args, True, refine=True, patches=True,
                                       contours=options.hard_edges and options.follow_contours,
                                       marks=edge_marks(mesh, options.normals, layers), cage_scale=2.2)
            except OpenSymmetryBoundary:
                if getattr(options, "mirror_side", 0):
                    raise
                marks = edge_marks(mesh,options.normals)
        if marks is not None:
            features.extend(marks.legacy_features())
    if getattr(options, "mirror_side", 0):
        if options.vertex_color or has_guides:
            raise ValueError("Mirroring a chosen side requires disabling vertex-color density and flow guides.")
        return _remesh_surface(*args, True, refine=True, patches=True,
                               contours=options.hard_edges and options.follow_contours, mirror=True)
    if (len(axes) == 1 and contour_requested(mesh, options, target)
            and not (features or regions or has_guides or options.vertex_color)):
        try:
            return _remesh_surface(*args, True, refine=True, patches=True, contours=True, mirror=True)
        except OpenSymmetryBoundary:
            pass
        except (ValueError, RuntimeError) as exc:
            raise ValueError(f"Mirrored contour grid: {exc}") from exc
    if getattr(options,"plan_rows",True) and options.adapt_count and unconstrained:
        run_contours = local_grid_allowed and contour_requested(mesh,options,target)
        if run_contours:
            if use_detail and not (soft_face_sets or features) and len(mesh.polygons) >= 2 * target:
                library = ctypes.CDLL(str(Path(engine).with_name("BRemeshField.dll")))
                try:
                    grid = coarsened_grid_proxy(mesh, target, library)
                    if grid is not None:
                        result = solve_contour_cage(args, grid)
                        if result is not None:
                            return result
                        del grid
                except (ValueError, RuntimeError) as exc:
                    print(f"B-remesh grid coarsening declined: {exc}", flush=True)
            result = solve_contour_cage(args)
            if result is not None:
                return result
        if (use_detail or explicit) and (not options.vertex_color or np.ptp(guided.paint_pitch(mesh, options)) < 1e-6):
            try:
                return _remesh_surface(*args, use_detail, refine=True, patches=True)
            except (ValueError, RuntimeError) as exc:
                print(f"B-remesh patch layout declined: {exc}", flush=True)
    try:
        return _remesh_surface(*args, use_detail, refine=True)
    except GridRefinementFailed:
        return _remesh_surface(*args, use_detail, refine=False)


def solve_contour_cage(args, grid=None):
    cage_scale = 1.0
    for attempt in range(2):
        try:
            return _remesh_surface(*args, True, refine=True, patches=True,
                                   contours=True, cage_scale=cage_scale, coarse_grid=grid)
        except (planner.CageFitError, planner.CageDensityError) as exc:
            if attempt == 0:
                cage_scale = min(2.5, exc.factor) if isinstance(exc, planner.CageDensityError) else 1.5
                progress.report(0.15, "Refining the contour cage")
                print(f"B-remesh refining contour cage: {exc}", flush=True)
            else:
                print(f"B-remesh contour layout declined: {exc}", flush=True)
        except (ValueError, RuntimeError) as exc:
            print(f"B-remesh contour layout declined: {exc}", flush=True)
            break
    return None


def _remesh_surface(context, owner, mesh, options, target, engine, axes, features,
                    local_grid_allowed, soft_face_sets, use_detail, *, refine, patches=False, contours=False, mirror=False, marks=None, cage_scale=1.0, coarse_grid=None):
    frame = normalized_frame(mesh, axes)
    progress.report(0.1, "Preparing surface for field-aligned remeshing")
    grid_target, grid_levels = target, 0
    while refine and use_detail and grid_target >= 131072:
        grid_target = round(grid_target / 4)
        grid_levels += 1
    budget = round(grid_target / (2.28 if grid_levels else 2.2)) if use_detail else proxy_budget(target)
    if patches:
        grid_target, grid_levels = max(64, round(target / (2.5 if use_detail else 4))), 0
        budget = round(grid_target / 2.2) if use_detail else proxy_budget(grid_target)
        budget = round(budget * cage_scale)
    reduced = marks is not None or triangle_count(mesh) > 2 * budget
    # Invalid imported fans can be repaired by simplify even when the
    # source triangle count already fits inside the proxy budget.
    library = ctypes.CDLL(str(Path(engine).with_name("BRemeshField.dll")))
    if soft_face_sets and not reduced:
        try:
            indexed_topology(mesh, library, source=True)
        except ValueError:
            reduced = True
    mirror_check = None
    planning_side = marks.side if marks else (getattr(options, "mirror_side", 0) or 1)
    if mirror and getattr(options, "mirror_one_side", False):
        from . import symmetry
        from functools import partial
        mirror_check = partial(symmetry.source_half_topology, axis=axes[0], side=planning_side,
                               tolerance=1e-5 / frame[0][0], library=library)
    if coarse_grid is not None:
        xyz, triangles, source_topology, face_shells = coarse_grid
        proxy, mirror_reference = manifold_proxy(xyz, triangles, budget)
    elif reduced:
        proxy, source_topology, face_shells, mirror_reference = simplify(
            mesh, budget, library, complex_budget=round(target / 2.2) if local_grid_allowed and not patches else None,
            preserve_connectivity=use_detail, marks=marks, mirror_check=mirror_check)
    else:
        proxy, source_topology, face_shells, mirror_reference = mesh.copy(), None, None, None
    if reduced and local_grid_allowed and not patches and multiple_handles(source_topology):
        # Preserve thin handles at the working resolution. Subdividing a
        # coarser grid can put new rows on the opposite wall of a small hole.
        use_detail = True
        grid_target, grid_levels = target, 0
    work = bpy.data.objects.new("B-remesh working surface", proxy)
    source = bpy.data.objects.new("B-remesh sampling surface", mesh)
    context.collection.objects.link(work)
    context.collection.objects.link(source)
    best = None
    best_matches = None
    try:
        for group in owner.vertex_groups:
            if group.name not in work.vertex_groups:
                work.vertex_groups.new(name=group.name)
        if marks is not None:
            marks.check_proxy(proxy)
            if len(proxy.polygons) > max(target + 1, target * 1.025):
                hint = " In F9 choose Explicit Marks Only." if soft_face_sets and not options.materials else ""
                raise ValueError(
                    f"The fixed marked network leaves {len(proxy.polygons):,} cage triangles "
                    f"for a target of {target:,} quads. Use Select Crowded Constraints in Edge Flow.{hint}"
                )
            if marks.region_layers and not axes and face_shells is None:
                from .marked import space_region_triangles
                space_region_triangles(proxy)
        proxy.transform(frame)
        try:
            expected = topology(proxy, clean=True)
        except ValueError as error:
            if grid_levels:
                raise GridRefinementFailed(str(error)) from error
            raise
        if mirror and any(borders for _, borders in expected):
            raise OpenSymmetryBoundary("Open source boundaries require the symmetric surface solver.")
        if source_topology is not None and source_topology != expected:
            if grid_levels:
                raise GridRefinementFailed("Coarsening changed the surface topology.")
            raise ValueError("Simplification changed the surface topology. Increase Quad Count.")
        if mirror:
            axis = axes[0]
            coords = mesh_values(proxy.vertices, "co", np.float32, 3)[:, axis]
            if coords.min() >= -1e-5 or coords.max() <= 1e-5:
                raise ValueError(f"The local {'XYZ'[axis]} symmetry plane misses the body. "
                                 "Place the object origin on its symmetry plane.")
            if mirror_check and mirror_reference is None:
                mirror_reference = mirror_check(mesh)
        if not reduced and sum(expected.values()) > 1:
            _, _, face_shells = indexed_topology(mesh, library, source=True)
        for i, axis in enumerate("xyz"):
            setattr(proxy, f"use_mirror_{axis}", i in axes)
        spacing = sqrt(sum(face.area for face in proxy.polygons) / target) / frame[0][0]
        # The source has no modifiers. Blender builds a BVH directly from the
        # full-resolution mesh without copying the triangles into Python.
        tree = BVHTree.FromObject(source, context.evaluated_depsgraph_get(), deform=False)
        to_source = frame.inverted()
        pitch = guided.paint_pitch(mesh, options)
        painted_source = None
        if soft_face_sets and use_detail:
            layer = mesh.attributes[".sculpt_face_set"]
            painted_source = tree, to_source, mesh_values(layer.data, "value", np.int32)
        lines = guided.prepare_lines(mesh, options, frame, features) if not (axes or painted_source) else []
        use_guided = not axes and (pitch is not None or bool(lines) or options.adaptive > 0)
        explicit_guides = options.guide_strength > 0 and (
            getattr(options, "flow_lines", ()) or guided.has_flow_guides(mesh)
        )
        if axes and (explicit_guides or pitch is not None):
            raise ValueError("Disable symmetry to use flow guides or vertex-color density on the general solver.")
        allow_fallback = use_guided and pitch is None and not explicit_guides
        best_guided = False
        best_repaired = False
        tracked = None
        mirror_source = None
        guess = target
        seed = 0
        tolerance = max(1, round(target * 0.025)) if options.adapt_count else 0
        attempted = set()
        error = "Field-aligned remeshing failed on this surface."
        fallback_pass = 2
        use_metric = False
        for attempt in range(1 if use_detail or patches else 8 if allow_fallback or pitch is not None else 4):
            if pitch is not None and attempt == 2 and best is None:
                use_metric = True
                guess, seed = target, 0
                attempted.clear()
            if allow_fallback and attempt == 2 and best is not None:
                fallback_pass = 4
            if allow_fallback and attempt >= fallback_pass + 4:
                break
            if allow_fallback and attempt == fallback_pass:
                if best is not None and options.adapt_count and abs(len(best.polygons) - target) <= .04 * target:
                    break
                use_guided = False
                guess, seed = target, 0
                attempted.clear()
            method = "marked" if marks is not None else "mirrored contour" if mirror else "patch" if patches else "dense" if use_detail else "guided" if use_guided else "surface"
            progress.report(0.30 + 0.075 * attempt, f"Solving {method} quad flow (pass {attempt + 1})")
            work.data = proxy.copy()
            if (guess, seed) in attempted:
                seed += 1
            attempted.add((guess, seed))
            try:
                if mirror:
                    from . import symmetry
                    candidate, half_signature = symmetry.solve(proxy, axes[0], mesh, library, tree, face_shells,
                                               to_source, spacing, target, marks=marks, contours=contours, side=planning_side)
                    scratch = work.data
                    work.data = candidate
                    bpy.data.meshes.remove(scratch)
                    status = {"FINISHED"}
                elif patches:
                    outline_source = (tree, to_source, spacing, face_shells) if contours else None
                    region_rows = bool(marks and marks.region_layers)
                    cage = (detail.build(proxy, grid_target, outline_source, region_rows=region_rows, painted=painted_source) if use_detail else guided.solve(
                        engine, proxy, grid_target, options.hard_edges, options.adaptive, seed,
                        tree, to_source, pitch, lines, spacing * frame[0][0] * (target/grid_target)**.5,
                    ))
                    try:
                        if topology(cage) != expected:
                            raise ValueError("The coarse patch cage changed shell topology.")
                        cage.transform(to_source)
                        source_lines = [(to_source @ a, to_source @ b, w) for a,b,w in lines]
                        def original_cage():
                            original = detail.build(proxy, grid_target, outline_source, split_long=False, region_rows=region_rows, painted=painted_source)
                            original.transform(to_source)
                            return original
                        candidate, tracker, tri_ids = planner.generate(
                            cage, mesh, library, tree, face_shells, spacing, target, source_lines,
                            options.hard_edges, alternate_cage=original_cage if contours else None,
                            check_density=contours and use_detail and marks is None,
                            region_rows=region_rows,
                        )
                    finally:
                        bpy.data.meshes.remove(cage)
                    scratch = work.data
                    work.data = candidate
                    bpy.data.meshes.remove(scratch)
                    status = {"FINISHED"}
                elif use_detail:
                    candidate = detail.build(
                        proxy, grid_target, region_rows=bool(marks and marks.region_layers),
                        painted=painted_source,
                    )
                    scratch = work.data
                    work.data = candidate
                    bpy.data.meshes.remove(scratch)
                    status = {"FINISHED"}
                elif use_guided:
                    solve = guided.metric_solve if use_metric else guided.solve
                    candidate = solve(
                        engine, proxy, guess, options.hard_edges or bool(features), options.adaptive,
                        seed, tree, to_source, pitch, lines, spacing * frame[0][0],
                    )
                    scratch = work.data
                    work.data = candidate
                    bpy.data.meshes.remove(scratch)
                    status = {"FINISHED"}
                else:
                    with context.temp_override(active_object=work, object=work):
                        status = bpy.ops.object.quadriflow_remesh(
                            target_faces=guess,
                            use_mesh_symmetry=bool(axes),
                            use_preserve_sharp=options.hard_edges or bool(features),
                            use_preserve_boundary=True,
                            preserve_attributes=not reduced,
                            smooth_normals=True,
                            seed=seed,
                        )
                    candidate = work.data
                if status != {"FINISHED"} or not len(candidate.polygons):
                    continue
                count = len(candidate.polygons) * (4**grid_levels if use_detail else 1)
                print(f"B-remesh field pass {attempt + 1}: {guess:,} requested, {count:,} returned", flush=True)
                if use_guided and pitch is not None:
                    guess = min(8 * target, max(1, round(guess * target / count)))
                if len(candidate.loops) != 4 * len(candidate.polygons):
                    continue
                actual = topology(candidate)
                if mirror_reference is not None:
                    axis, side = axes[0], planning_side
                    original_half, mirrored = mirror_reference
                    if half_signature != original_half or actual != mirrored:
                        raise ValueError("The cage changed a shell, hole or boundary from the original planning half.")
                    if actual != expected or getattr(options, "mirror_side", 0):
                        mirror_source = (axis, side)
                        candidate["b_remesh_mirror_source"] = ("+" if side == 1 else "−") + "XYZ"[axis]
                    if actual != expected:
                        candidate["b_remesh_mirrored_topology"] = True
                        print(f"B-remesh verified source half {original_half} and mirrored topology {mirrored}", flush=True)
                        expected = mirrored
                if actual != expected:
                    error = "The quad layout changed the number of shells, holes, or open boundaries."
                    if mirror and not getattr(options, "mirror_one_side", False):
                        error += " Enable Mirror One Side to copy the planning half, or disable symmetry to retain both sides."
                    print(f"B-remesh rejected topology {actual}; expected {expected}", flush=True)
                    continue
                if not patches:
                    candidate.transform(to_source)
                matches = None
                if mirror:
                    tracker, tri_ids, matches = symmetry.track_source(
                        candidate, mesh, library, tree, face_shells, axes[0], spacing,
                        getattr(options, "mirror_one_side", False), mirror_source is not None,
                    )
                elif patches:
                    matches = face_shells[tracker.polygons[tri_ids]] if face_shells is not None else None
                elif not axes:
                    vertex_shells = (
                        indexed_topology(candidate, library)[1] if face_shells is not None else None
                    )
                    levels = grid_levels if use_detail else 0
                    fit_spacing = spacing * 2**levels
                    matches = project_geometry(tree, candidate, fit_spacing, face_shells, vertex_shells)
                    for _ in range(levels):
                        detail.relax_grid(candidate, source_sampler(tree, face_shells, matches, fit_spacing),
                                          options.hard_edges)
                        refined = detail.subdivide(candidate)
                        work.data = refined
                        bpy.data.meshes.remove(candidate)
                        candidate = refined
                        vertex_shells = indexed_topology(candidate, library)[1] if face_shells is not None else None
                        fit_spacing *= .5
                        matches = project_geometry(tree, candidate, fit_spacing, face_shells, vertex_shells, backtrack=True)
                if use_detail and not patches:
                    detail.relax_grid(candidate, source_sampler(tree, face_shells, matches, spacing),
                                      options.hard_edges)
                    if grid_levels:
                        sample = source_sampler(tree, face_shells, matches, spacing)
                        ring = mesh_values(candidate.loops, "vertex_index", np.int32).reshape(-1, 4)
                        xyz = mesh_values(candidate.vertices, "co", np.float32, 3)
                        changed = np.zeros(len(xyz), dtype=bool)
                        for i, point in enumerate(xyz):
                            hit, _, face, _ = tree.find_nearest(point, spacing * .75)
                            if hit is None or (matches is not None and face_shells[face] != matches[i]):
                                xyz[i] = sample(point, i)[0]
                                changed[i] = True
                        if changed.any():
                            affected = ring[changed[ring].any(axis=1)]
                            before = mesh_values(candidate.vertices, "co", np.float32, 3)[affected]
                            after = xyz[affected]
                            def face_normals(q):
                                return np.cross(q[:,2] - q[:,0], q[:,3] - q[:,1])
                            if np.any((face_normals(before) * face_normals(after)).sum(axis=1) <= 0):
                                raise ValueError("A refined quad reversed on its source sheet.")
                            candidate.vertices.foreach_set("co", xyz.ravel())
                            candidate.update()
                if marks is None:
                    transfer_features(candidate, features, max(spacing * 0.12, 1e-9))
                if patches and abs(count-target) > max(1, .025*target):
                    raise ValueError("Shared strip counts missed the requested budget.")
                repair_hit = (tracker.sampler(tri_ids) if patches
                              else source_sampler(tree, face_shells, matches, spacing))
                repaired = not axes and repair_geometry(candidate, mesh, repair_hit)
                if marks is not None:
                    marks.apply(candidate)
                if best is None or abs(count - target) < abs(len(best.polygons) - target):
                    if best is not None:
                        bpy.data.meshes.remove(best)
                    if patches:
                        if repaired:
                            fitted = mesh_values(candidate.vertices, "co", np.float32, 3)
                            closest, tri_ids = tracker.walk(fitted, tri_ids)
                            if np.linalg.norm(closest-fitted, axis=1).max() > .75*spacing:
                                raise ValueError("Fold repair left the tracked input sheet.")
                            candidate.attributes["b_remesh_source_triangle"].data.foreach_set("value", tri_ids)
                        if use_detail and not mirror and marks is None:
                            planner.improve_stretched(candidate, tracker, tri_ids)
                            if contours:
                                from . import redirection
                                updated, tri_ids = redirection.repair(candidate, tracker, tri_ids, spacing, target)
                                if updated != candidate:
                                    work.data = updated
                                    bpy.data.meshes.remove(candidate)
                                    candidate = updated
                                    count = len(candidate.polygons)
                                    matches = face_shells[tracker.polygons[tri_ids]] if face_shells is not None else None
                        tracked = tracker, tri_ids
                    best = candidate
                    best_matches = matches
                    best_guided = use_guided or use_detail
                    best_repaired = repaired
                if abs(count - target) <= tolerance:
                    break
                if not use_guided or pitch is None:
                    corrected = round(guess * target / count)
                    guess = min((8 if use_guided else 2) * target, max(1, corrected))
            except (planner.CageFitError, planner.CageDensityError):
                raise
            except (RuntimeError, ValueError) as exc:
                error = str(exc)
                print(f"B-remesh rejected field pass {attempt + 1}: {error}", flush=True)
            finally:
                candidate = work.data
                work.data = proxy
                if candidate != best:
                    bpy.data.meshes.remove(candidate)
        if best is None:
            if grid_levels:
                raise GridRefinementFailed(error)
            raise ValueError(error)
        if not options.adapt_count and len(best.polygons) != target:
            raise ValueError(
                f"Field-aligned remeshing found {len(best.polygons):,} quads. "
                "Enable Adapt Quad Count to use an approximate target."
            )
        progress.report(0.86, "Fitting quads and transferring regions from the input surface")
        restore_layers = reduced or best_guided
        if restore_layers:
            for material in mesh.materials:
                best.materials.append(material)
        source_hit = source_sampler(tree, face_shells, best_matches, spacing)
        sample_regions(mesh, best, source_hit, tracked, mirror_source)
        if restore_layers:
            for uv in mesh.uv_layers:
                layer = best.uv_layers.new(name=uv.name, do_init=False)
                layer.active_render = uv.active_render
                if uv == mesh.uv_layers.active:
                    best.uv_layers.active = layer
            for color in mesh.color_attributes:
                layer = best.color_attributes.new(color.name, color.data_type, color.domain)
                if color == mesh.color_attributes.active_color:
                    best.color_attributes.active_color = layer
            if mesh.attributes.get(".sculpt_mask") is not None:
                best.attributes.new(".sculpt_mask", "FLOAT", "POINT")
        # The painted fit reuses B-remesh's cross-field transport on the new
        # quads. Keep the extracted region graph and its junctions in place.
        painted = (
            not axes and not features and marks is None and face_shells is None and len(set(region_labels(best))) > 1
        )
        if painted:
            progress.report(0.90, "Fitting quad directions along painted regions")
            unpainted = mesh_values(best.vertices, "co", np.float32, 3)
            fit_regions(
                mesh,
                best,
                options,
                engine,
                fair_guides=False,
                adaptive=options.adaptive,
                tree=tree,
            )
        repaired = False
        if painted:
            try:
                repaired = repair_geometry(best, mesh, source_hit)
            except ValueError:
                best.vertices.foreach_set("co", unpainted.ravel())
                best.update()
                repaired = True
            if repaired:
                sample_regions(mesh, best, source_hit)
        if restore_layers or painted or best_matches is not None or best_repaired:
            sample_surface(mesh, best, face_tree=tree, has_groups=bool(owner.vertex_groups),
                           source_hit=source_hit, tracked=tracked, mirror_source=mirror_source)
        result, best = best, None
        return result
    finally:
        remaining = work.data
        bpy.data.objects.remove(work, do_unlink=True)
        bpy.data.objects.remove(source, do_unlink=True)
        bpy.data.meshes.remove(remaining)
        if best is not None:
            bpy.data.meshes.remove(best)

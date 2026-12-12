"""Check the general Blender solver on curved, open, and dense surfaces."""

from collections import Counter
import sys
from time import perf_counter

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from feature_remesh.surface import mesh_values, topology


def remesh(obj, target, expected, *, close_to_target=0.08):
    mesh = obj.data
    reference = bpy.data.objects.new("Verification reference", mesh)
    bpy.context.collection.objects.link(reference)
    settings = bpy.context.scene.feature_remesh_settings
    settings.hide_input = True
    bpy.context.scene.feature_remesh_target = target
    started = perf_counter()
    try:
        assert bpy.ops.object.feature_remesh() == {"FINISHED"}
        elapsed = perf_counter() - started
        result = obj.data
        assert result != mesh
        assert abs(len(result.polygons) - target) <= target * close_to_target
        assert all(face.loop_total == 4 and face.area > 0 for face in result.polygons)
        quads = mesh_values(result.loops, "vertex_index", np.int32).reshape(-1, 4)
        corners = mesh_values(result.vertices, "co", np.float32, 3)[quads]
        edges = np.roll(corners, -1, axis=1) - corners
        turns = np.cross(np.roll(edges, 1, axis=1), edges)
        folded = ((turns * turns.sum(axis=1, keepdims=True)).sum(axis=2) <= 0).any(axis=1)
        assert not folded.any(), (obj.name, int(folded.sum()))
        assert topology(result) == expected
        tree = BVHTree.FromObject(reference, bpy.context.evaluated_depsgraph_get(), deform=False)
        spacing = (sum(face.area for face in result.polygons) / len(result.polygons)) ** 0.5
        distance = np.array([tree.find_nearest(vertex.co)[3] for vertex in result.vertices])
        assert np.quantile(distance, 0.95) < 0.08 * spacing
        assert distance.max() < 0.75 * spacing
        result_tree = BVHTree.FromObject(obj, bpy.context.evaluated_depsgraph_get(), deform=False)
        def center_error(surface, other_tree):
            sample = np.linspace(0, len(surface.polygons) - 1, min(4096, len(surface.polygons)), dtype=int)
            return np.quantile([other_tree.find_nearest(surface.polygons[int(i)].center)[3]
                                for i in sample], .95) / spacing

        center_errors = center_error(mesh, result_tree), center_error(result, tree)
        print(
            f"{obj.name}: {len(mesh.polygons):,} -> {len(result.polygons):,} quads in "
            f"{elapsed:.2f}s, 95th-percentile vertex distance {np.quantile(distance, 0.95):.3g}, "
            f"sampled p95 center distance (input/output) {center_errors[0]:.3g}/{center_errors[1]:.3g} mean edge lengths",
            flush=True,
        )
        return result
    finally:
        bpy.data.objects.remove(reference, do_unlink=True)
        if not mesh.users:
            bpy.data.meshes.remove(mesh)


def verify_open_saddle(close_sheets=False):
    n = 52 if close_sheets else 56
    gap = 0.004
    offsets = (0, gap) if close_sheets else (0,)

    def height(x, y):
        return 0.45 * (x * x - y * y) + 0.1 * np.sin(4 * x + 2 * y)

    points = [
        (x, y, height(x, y) + offset)
        for offset in offsets
        for y in np.linspace(-1, 1, n)
        for x in np.linspace(-1, 1, n)
    ]
    faces = []
    for sheet in range(len(offsets)):
        for y in range(n - 1):
            for x in range(n - 1):
                i = sheet * n * n + y * n + x
                faces.extend(((i, i + 1, i + n + 1), (i, i + n + 1, i + n)))
    mesh = bpy.data.meshes.new("Saddle")
    mesh.from_pydata(points, [], faces)
    if close_sheets:
        mask = mesh.attributes.new(".sculpt_mask", "FLOAT", "POINT")
        mask.data.foreach_set("value", np.repeat([.25, .75], n*n).astype(np.float32))
        labels = mesh.attributes.new(".sculpt_face_set", "INT", "FACE")
        labels.data.foreach_set("value", np.repeat([1, 2], len(faces) // 2).astype(np.int32))
    obj = bpy.data.objects.new("Close painted sheets" if close_sheets else "Open saddle", mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    result = remesh(
        obj, 1300 if close_sheets else 700, Counter({(1, 1): len(offsets)}), close_to_target=0.12
    )
    if close_sheets:
        xyz = mesh_values(result.vertices, "co", np.float32, 3)
        upper = xyz[:, 2] - height(*xyz[:, :2].T) > gap / 2
        corners = mesh_values(result.loops, "vertex_index", np.int32).reshape(-1, 4)
        labels = mesh_values(result.attributes[".sculpt_face_set"].data, "value", np.int32)
        mask = mesh_values(result.attributes[".sculpt_mask"].data, "value", np.float32)
        assert np.allclose(mask, np.where(upper, .75, .25))
        assert set(labels) == {1, 2}
        assert np.all(upper[corners] == (labels[:, None] == 2))
    bpy.data.objects.remove(obj, do_unlink=True)


def verify_small_shells():
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=32, radius=0.0005)
    source = bpy.context.object
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=0.00025, location=(0.00083, 0, 0))
    source.select_set(True)
    bpy.context.view_layer.objects.active = source
    bpy.ops.object.join()
    source.name = "Two small shells"
    remesh(source, 800, Counter({(2, 0): 2}), close_to_target=0.12)
    bpy.data.objects.remove(source, do_unlink=True)


def verify_indexed_open_patches():
    import ctypes
    from pathlib import Path
    from feature_remesh import executable
    from feature_remesh.surface import (
        anchored_shells,
        edge_marks,
        indexed_mesh,
        indexed_topology,
        simplify,
    )

    points, faces = [], []
    for n, z, step in ((32, 0, 1), (4, 0.01, 0.1), (4, 0.02, 0.1)):
        first = len(points)
        points.extend((x * step, y * step, z) for y in range(n) for x in range(n))
        grid = np.arange(first, len(points)).reshape(n, n)
        faces.extend(
            np.stack(
                (grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]), axis=-1
            ).reshape(-1, 4)
        )
    source = indexed_mesh(
        "Marked panel with small open sheets", np.asarray(points), np.asarray(faces)
    )
    proxy = None
    try:
        source.edges[0].use_edge_sharp = True
        face_sets = source.attributes.new(".sculpt_face_set", "INT", "FACE")
        face_sets.data.foreach_set(
            "value",
            np.r_[np.ones(31 * 31, np.int32), np.repeat([2, 3], 9)].astype(np.int32),
        )
        marks = edge_marks(source, False, [".sculpt_face_set"])
        library = ctypes.CDLL(
            str(Path(executable(bpy.context)).with_name("BRemeshField.dll"))
        )
        proxy, signature, source_ids, _ = simplify(source, 200, library, marks=marks)
        topology, vertex_ids, _ = indexed_topology(proxy, library)
        assert topology == signature == Counter({(1, 1): 3})
        labels = anchored_shells(proxy, vertex_ids)
        xyz = mesh_values(proxy.vertices, "co", np.float32, 3)
        for offset, start in ((18, 32 * 32), (9, 32 * 32 + 16)):
            positions = xyz[labels == source_ids[-offset]]
            assert set(map(tuple, positions)) == set(
                map(tuple, np.asarray(points[start : start + 16], np.float32))
            )
        marks.check_proxy(proxy)
    finally:
        if proxy is not None:
            bpy.data.meshes.remove(proxy)
        bpy.data.meshes.remove(source)


def verify_panel_input_cleanup():
    import ctypes
    from pathlib import Path
    from feature_remesh import executable, marked, panel_curves
    from feature_remesh.surface import indexed_mesh
    from feature_remesh.tracking import SourceTriangles

    # These two concave quads touch at the endpoints of their private
    # diagonals. They represent two separate open sheets.
    xyz = np.array([(0, 0, 0), (2, -1, 0), (1, 0, 0), (2, 1, 0),
                    (2, 0, -1), (2, 0, 1)], np.float32)
    source = indexed_mesh("Touching panel diagonals", xyz, np.array([[0, 1, 2, 3], [0, 4, 2, 5]]))
    try:
        library = ctypes.CDLL(str(Path(executable(bpy.context)).with_name("BRemeshField.dll")))
        tracker = SourceTriangles(source, library)
        marks = marked.EdgeMarks(source, np.array([0]), {})
        points, faces, parents, signature, shells, pins = panel_curves.repair_panel_input(
            source, tracker, library, np.array([0]), marks)
        assert signature == Counter({(1, 1): 2}) and len(set(shells)) == 2
        assert len(pins) == 2 and (points[pins] == xyz[0]).all()
        assert set(parents) == set(range(4))
        assert np.allclose(points[marks.pairs], marks.source_xyz) or np.allclose(
            points[marks.pairs][:, ::-1], marks.source_xyz)
        # Every emitted child lies on the same plane as its original polygon.
        for face, parent in zip(faces, parents):
            assert (points[face, 2 if tracker.polygons[parent] == 0 else 1] == 0).all()
        assert len(source.vertices) == 6 and len(source.polygons) == 2
    finally:
        bpy.data.meshes.remove(source)


def verify_split_import():
    import ctypes
    from pathlib import Path
    from feature_remesh import executable
    from feature_remesh.surface import stitch_import
    # Four disconnected triangle records are a closed tetrahedron after
    # resolving the corner splits. A fifth triangle is a loose flap on edge AB.
    a, b, c, d = (0,0,0), (1,0,0), (0,1,0), (0,0,1)
    positions = np.array([a,c,b, a,b,d, b,c,d, c,a,d, a,b,(0,-1,0)], dtype=np.float32)
    tris = np.arange(len(positions), dtype=np.int32).reshape(-1, 3)
    mesh = bpy.data.meshes.new("Split import")
    try:
        mesh.from_pydata(positions.tolist(), [], tris.tolist())
        mesh.calc_loop_triangles()
        library = ctypes.CDLL(str(Path(executable(bpy.context)).with_name("BRemeshField.dll")))
        points, faces, signature, _ = stitch_import(mesh, positions, tris, library)
        assert len(points) == 4 and len(faces) == 4 and signature == Counter({(2, 0): 1})
        assert len(mesh.vertices) == 15 and len(mesh.polygons) == 5
    finally:
        bpy.data.meshes.remove(mesh)


def verify_branching_import():
    import ctypes
    from pathlib import Path
    from feature_remesh import executable
    from feature_remesh.marked import EdgeMarks, marked_edges
    from feature_remesh.surface import _stitched_surface, indexed_mesh, manifold_proxy

    library = ctypes.CDLL(
        str(Path(executable(bpy.context)).with_name("BRemeshField.dll"))
    )
    xyz = np.array(
        [(0, 0, 0), (2, 0, 0), (0, 1, 0), (0, 0, 1), (0, -1, 0), (0, 0, -1)], np.float32
    )
    tetra = [(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)]
    # Keep a dangling sheet only when its removal would lose the mark.
    flap = np.asarray([*tetra, (0, 1, 4)], np.int32)
    source = indexed_mesh("Marked flap", xyz[:5], flap)
    try:
        source.calc_loop_triangles()
        edges = mesh_values(source.edges, "vertices", np.int32, 2)
        for endpoints, keep_flap in [((0, 4), True), ((0, 1), False)]:
            ids = np.flatnonzero((np.sort(edges, axis=1) == endpoints).all(axis=1))
            marks = EdgeMarks(source, ids, {"use_edge_sharp": np.ones(len(edges), bool)})
            points, faces, signature, *_ = _stitched_surface(
                source, xyz[:5], flap, library, marks, 6
            )
            expected = Counter({(2, 0): 1})
            if keep_flap:
                expected[(1, 1)] = 1
            assert signature == expected
            assert np.array_equal(np.sort(points[marks.pairs[0]], axis=0),
                                  np.sort(xyz[list(endpoints)], axis=0))
    finally:
        bpy.data.meshes.remove(source)
    # Two closed pieces sharing an indexed edge, and a closed piece meeting
    # an open two-triangle sheet along that same edge.
    for other, split, expected in [
        ([(0, 4, 1), (0, 1, 5), (1, 4, 5), (4, 0, 5)], False, Counter({(2, 0): 2})),
        ([(6, 4, 7), (6, 7, 5), (7, 4, 5), (4, 6, 5)], True, Counter({(2, 0): 2})),
        ([(0, 1, 4), (4, 1, 5)], False, Counter({(2, 0): 1, (1, 1): 1})),
    ]:
        tri = np.asarray(tetra + other, np.int32)
        positions = np.vstack((xyz, xyz[:2])) if split else xyz
        source = indexed_mesh("Branch import fixture", positions, tri)
        proxy = None
        try:
            edges = mesh_values(source.edges, "vertices", np.int32, 2)
            mark = np.flatnonzero((np.sort(edges, axis=1) == (0, 1)).all(axis=1))
            assert len(mark) == 1
            marks = EdgeMarks(
                source, mark, {"use_edge_sharp": np.ones(len(edges), bool)}
            )
            source.calc_loop_triangles()
            points, faces, signature, regions, pins, shells = _stitched_surface(
                source, positions, tri, library, marks, len(tri)
            )
            assert signature == expected and len(np.unique(regions)) == 2
            assert len(np.unique(regions[:4])) == len(np.unique(regions[4:])) == 1
            assert regions[0] != regions[-1]

            def area(points, faces):
                a, b, c = points[faces].transpose(1, 0, 2)
                return np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() * 0.5

            assert np.isclose(area(points, faces), area(positions, tri))
            assert len(source.vertices) == len(positions) and len(source.polygons) == len(tri)
            proxy, _ = manifold_proxy(
                points, faces, len(faces), marks, pins=pins, shells=shells
            )
            marks.check_proxy(proxy)
            pairs, labels = marked_edges(proxy)
            assert len(pairs) == (2 if split else 4) and (labels == 1).all()
            assert topology(proxy) == expected
        finally:
            if proxy is not None:
                bpy.data.meshes.remove(proxy)
            bpy.data.meshes.remove(source)

    # Three free leaves on the same edge must survive flap cleanup.
    tri = np.asarray([(0, 1, i) for i in (2, 3, 4)], np.int32)
    source = indexed_mesh("Three incident leaves", xyz[:5], tri)
    try:
        source.calc_loop_triangles()
        _, _, signature, regions, _, _ = _stitched_surface(source, xyz[:5], tri, library, None, 6)
        assert signature == Counter({(1, 1): 3}) and len(np.unique(regions)) == 3
    finally:
        bpy.data.meshes.remove(source)


def subdivide_input(obj):
    modifier = obj.modifiers.new("Sculpt density", "SUBSURF")
    modifier.levels = 4
    modifier.subdivision_type = "SIMPLE"
    bpy.ops.object.modifier_apply(modifier=modifier.name)
    return obj.data


def verify_dense_sheets(target=5000):
    # A thin open pair exercises shell correspondence and painted mask transfer
    # on a multi-million-face proxy reduction.
    n = 56
    faces = []
    points = []
    for layer in range(2):
        start = len(points)
        for y in np.linspace(-1, 1, n):
            for x in np.linspace(-1, 1, n):
                points.append((x, y, .04*layer))
        for y in range(n-1):
            for x in range(n-1):
                i = start + y*n + x
                faces.append((i, i+1, i+n+1, i+n))
    mesh = bpy.data.meshes.new("Parallel sheets")
    mesh.from_pydata(points, [], faces)
    obj = bpy.data.objects.new("Dense parallel sheets", mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    mesh = subdivide_input(obj)
    xyz = mesh_values(mesh.vertices, "co", np.float32, 3)
    upper = xyz[:, 2] > .02
    def height(x, y):
        return .16*np.sin(3*x)*np.cos(4*y)
    xyz[:, 2] = height(*xyz[:, :2].T) + upper * .008
    mesh.vertices.foreach_set("co", xyz.ravel())
    mesh.update()
    mask = mesh.attributes.new(".sculpt_mask", "FLOAT", "POINT")
    mask.data.foreach_set("value", upper.astype(np.float32))
    result = remesh(obj, target, Counter({(1, 1): 2}))
    if target >= 65536:
        assert result.attributes.get("b_remesh_source_triangle")
    coords = mesh_values(result.vertices, "co", np.float32, 3)
    upper = coords[:, 2] - height(*coords[:, :2].T) > .004
    assert np.allclose(mesh_values(result.attributes[".sculpt_mask"].data, "value", np.float32), upper)
    bpy.data.objects.remove(obj, do_unlink=True)


def verify_dense_torus():
    bpy.ops.mesh.primitive_torus_add(
        major_segments=128, minor_segments=48, major_radius=1.5, minor_radius=0.5
    )
    obj = bpy.context.object
    mesh = subdivide_input(obj)
    xyz = mesh_values(mesh.vertices, "co", np.float32, 3)
    heading = np.arctan2(xyz[:, 1], xyz[:, 0])
    radius = np.linalg.norm(xyz[:, :2], axis=1)
    width = 0.88 + 0.18 * np.cos(5 * heading) + 0.12 * np.sin(7 * heading)
    radius = 1.5 + (radius - 1.5) * width
    xyz[:, 0], xyz[:, 1] = radius * np.cos(heading), radius * np.sin(heading)
    xyz[:, 2] = xyz[:, 2] * width + 0.3 * np.sin(3 * heading)
    mesh.vertices.foreach_set("co", xyz.ravel())
    mesh.update()
    group = obj.vertex_groups.new(name="Constant weights")
    group.add(list(range(len(mesh.vertices))), 0.5, "REPLACE")
    mask = mesh.attributes.new(".sculpt_mask", "FLOAT", "POINT")
    mask.data.foreach_set("value", np.ascontiguousarray((np.sin(heading) + 1) / 2))
    labels = mesh.attributes.new(".sculpt_face_set", "INT", "FACE")
    corner_vertices = mesh_values(mesh.loops, "vertex_index", np.int32)
    labels.data.foreach_set(
        "value", np.ascontiguousarray(1 + (xyz[corner_vertices[::4], 1] > 0), dtype=np.int32)
    )
    obj.name = "Painted wavy torus"
    result = remesh(obj, 5000, Counter({(0, 0): 1}))
    uv = result.uv_layers.active
    assert uv and any(loop.vector.length > 0 for loop in uv.uv)
    assert {value.value for value in result.attributes[".sculpt_face_set"].data} == {1, 2}
    assert max(value.value for value in result.attributes[".sculpt_mask"].data) > 0.95
    assert all(
        vertex.groups and abs(vertex.groups[0].weight - 0.5) < 1e-5
        for vertex in result.vertices
    )
    bpy.data.objects.remove(obj, do_unlink=True)


def verify_dense_lobes(target=5000):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=128, ring_count=96)
    obj = bpy.context.object
    mesh = subdivide_input(obj)
    xyz = mesh_values(mesh.vertices, "co", np.float32, 3)
    x, y, z = xyz.T
    angle = np.arctan2(y, x)
    ribs = 0.78 + 0.22 * np.cos(6 * angle + 2 * z) * (1 - z**2)
    xyz[:, 0] = x * ribs + 0.28 * z**2
    xyz[:, 1] = y * ribs * (1 + 0.15 * z)
    xyz[:, 2] = z * 1.8 + 0.1 * np.sin(5 * angle) * (1 - z**2)
    mesh.vertices.foreach_set("co", xyz.ravel())
    mesh.update()
    obj.name = "Lobed sculpt"
    result = remesh(obj, target, Counter({(2, 0): 1}))
    if target >= 65536:
        assert result.attributes.get("b_remesh_source_triangle")
    bpy.data.objects.remove(obj, do_unlink=True)


verify_indexed_open_patches()
verify_panel_input_cleanup()
verify_split_import()
verify_branching_import()
verify_open_saddle()
verify_open_saddle(close_sheets=True)
verify_small_shells()
if "--dense" in sys.argv or "--torus" in sys.argv:
    verify_dense_torus()
if "--dense" in sys.argv or "--lobes" in sys.argv:
    verify_dense_lobes()
if "--dense" in sys.argv or "--sheets" in sys.argv:
    verify_dense_sheets()
if "--patch-scale" in sys.argv:
    verify_dense_lobes(65536)
    verify_dense_sheets(65536)
print("B-remesh general surface verification passed")

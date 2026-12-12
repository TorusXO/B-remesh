"""Background Blender regression for closed eye and mouth face sets."""

import bpy
import numpy as np
from feature_remesh import planner
from feature_remesh.surface import mesh_values, topology


def check_loops(mesh, name):
    cells = mesh_values(mesh.loops, "vertex_index", np.int32).reshape(-1, 4)
    edges, ids = planner.edge_table(cells)
    assert np.all(np.bincount(ids.ravel()) == 2)
    labels = mesh_values(mesh.attributes[name].data, "value", np.int32)
    incident = np.argsort(ids.ravel(), kind="stable").reshape(-1, 2)
    seam = np.ptp(labels[incident // 4], axis=1) > 0
    # Follow the opposite side of each seam quad twice. Every painted
    # island must have closed parallel rows on both sides of its rim.
    for label in np.unique(labels):
        corners = incident[seam].ravel()
        corners = corners[labels[corners // 4] == label]
        for _ in range(2):
            faces, side = np.divmod(corners, 4)
            assert np.all(labels[faces] == label)
            opposite = ids[faces, (side + 2) % 4]
            assert not np.any(seam[opposite])
            degree = np.unique(edges[opposite], return_counts=True)[1]
            assert np.all(degree == 2), (label, degree.max())
            neighbors = incident[opposite]
            corners = np.where(neighbors[:, 0] // 4 == faces, neighbors[:, 1], neighbors[:, 0])
    p = mesh_values(mesh.vertices, "co", np.float32, 3)[cells]
    sides = np.roll(p, -1, axis=1) - p
    turns = np.cross(np.roll(sides, 1, axis=1), sides)
    assert np.all((turns * turns.sum(axis=1, keepdims=True)).sum(axis=2) > 0)
    return len(edges[seam])


def run():
    bpy.ops.mesh.primitive_uv_sphere_add(segments=112, ring_count=88)
    obj = bpy.context.object
    mesh = obj.data
    xyz = mesh_values(mesh.vertices, "co", np.float32, 3)
    x, y, z = xyz.T.copy()
    xyz[:, 0] *= 0.88 + 0.12 * z
    xyz[:, 2] *= 1.27
    nose = np.exp(-((x / 0.16) ** 2 + ((z + 0.01) / 0.23) ** 2))
    eyes = np.exp(-(((abs(x) - 0.37) / 0.21) ** 2 + ((z - 0.22) / 0.15) ** 2))
    xyz[:, 1] = 0.8 * y + np.clip(-y, 0, 1) * (0.11 * eyes - 0.23 * nose)
    mesh.vertices.foreach_set("co", xyz.ravel())
    mesh.update()
    x, y, z = mesh_values(mesh.polygons, "center", np.float32, 3).T
    ids = np.ones(len(x), np.int32)
    for label, cx, cz, rx, rz in (
        (2, -0.34, 0.27, 0.23, 0.16),
        (3, 0.34, 0.27, 0.23, 0.16),
        (4, 0, -0.37, 0.30, 0.14),
    ):
        radius = ((x - cx) / rx) ** 2 + ((z - cz) / rz) ** 2
        ids[(y < 0) & (radius < 1)] = label
        ids[(y < 0) & (radius < 0.24)] = label + 3
    mesh.attributes.new(".sculpt_face_set", "INT", "FACE").data.foreach_set("value", ids)
    signature = topology(mesh)
    scene = bpy.context.scene
    scene.feature_remesh_target = 5000
    scene.feature_remesh_settings.face_set_loops = True
    scene.feature_remesh_settings.materials = False
    scene.feature_remesh_settings.hide_input = True
    assert bpy.ops.object.feature_remesh() == {"FINISHED"}
    out = obj.data
    assert out.get("b_remesh_loop_result") == "Face Set Loops", out.get("b_remesh_loop_result")
    assert topology(out) == signature and abs(len(out.polygons) - 5000) <= 200
    assert set(mesh_values(out.attributes[".sculpt_face_set"].data, "value", np.int32)) == set(
        range(1, 8)
    )
    seam = check_loops(out, ".sculpt_face_set")
    print(
        f"Eyes and mouth: {len(out.polygons)} quads, {seam} seam edges, two closed rows on both sides of all six boundaries."
    )


def check_junctions():
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=48)
    obj = bpy.context.object
    source = obj.data
    x, y, z = mesh_values(source.polygons, "center", np.float32, 3).T
    labels = np.where(z > 0, 2 + (x > 0).astype(int) + 2 * (y > 0), 1)
    source.attributes.new(".sculpt_face_set", "INT", "FACE").data.foreach_set(
        "value", labels.astype(np.int32)
    )

    def junction_vertices(mesh):
        ids = mesh_values(mesh.loops, "edge_index", np.int32)
        incidence = np.argsort(ids).reshape(-1, 2)
        faces = np.repeat(
            np.arange(len(mesh.polygons)), mesh_values(mesh.polygons, "loop_total", np.int32)
        )
        labels = mesh_values(mesh.attributes[".sculpt_face_set"].data, "value", np.int32)
        boundaries = np.ptp(labels[faces[incidence]], axis=1) > 0
        edges = mesh_values(mesh.edges, "vertices", np.int32, 2)[boundaries]
        degree = np.bincount(edges.ravel(), minlength=len(mesh.vertices))
        xyz = mesh_values(mesh.vertices, "co", np.float32, 3)
        return sorted((*p.round(5), d) for p, d in zip(xyz[degree > 2], degree[degree > 2]))

    original = junction_vertices(source)
    assert sorted(v[-1] for v in original) == [3, 3, 3, 3, 4]
    scene = bpy.context.scene
    scene.feature_remesh_target = 2000
    scene.feature_remesh_settings.face_set_loops = True
    assert bpy.ops.object.feature_remesh() == {"FINISHED"}
    mesh = obj.data
    assert mesh.get("b_remesh_loop_result") == "Face Set Loops"
    assert junction_vertices(mesh) == original
    assert topology(mesh) == topology(source) and all(len(p.vertices) == 4 for p in mesh.polygons)
    print("Three-way and four-way face-set junctions preserved")


def check_corner_spacing():
    from feature_remesh.patch_layout import relax_surface
    from feature_remesh.surface import indexed_mesh

    grid = np.arange(64).reshape(8, 8)
    cells = np.stack((grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]), axis=-1).reshape(
        -1, 4
    )
    y, x = np.indices(grid.shape)
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(grid.size)))
    inside = grid[1:-1, 1:-1].ravel()
    points[inside, :2] += np.random.default_rng(26).normal(0, 0.42, (len(inside), 2))
    mesh = indexed_mesh("Corner spacing regression", points, cells)
    pinned = np.setdiff1d(grid, inside)

    def aspect():
        rings = mesh_values(mesh.vertices, "co", np.float32, 3)[cells]
        edges = np.linalg.norm(rings - np.roll(rings, 1, axis=1), axis=2)
        return edges.max(axis=1) / edges.min(axis=1)

    try:
        for repair_only in (True, False):
            before = aspect()
            relax_surface(
                mesh,
                mesh,
                repair_only=repair_only,
                pinned_vertices=pinned,
                project_hit=lambda p, v: (p, (0, 0, 1)),
                keep_regions=False,
            )
            assert np.all(aspect() <= np.maximum(4, before) + 1e-4)
        assert not np.allclose(mesh_values(mesh.vertices, "co", np.float32, 3), points)
    finally:
        bpy.data.meshes.remove(mesh)


def check_fragmented_face_sets():
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5)
    obj = bpy.context.object
    source = obj.data
    z = mesh_values(source.polygons, "center", np.float32, 3)[:, 2]
    labels = np.where(z > 0.13, 2, 1).astype(np.int32)
    speckles = np.arange(0, len(labels), 7)
    labels[speckles] = np.arange(3, len(speckles) + 3)
    layer = source.attributes.new(".sculpt_face_set", "INT", "FACE")
    layer.data.foreach_set("value", labels)
    bpy.context.scene.feature_remesh_target = 1000
    assert bpy.ops.object.feature_remesh() == {"FINISHED"}
    result = obj.data
    assert result["b_remesh_loop_result"].startswith("Face Set Flow")
    assert topology(source) == topology(result)
    assert abs(len(result.polygons) - 1000) <= 25
    assert all(len(p.vertices) == 4 for p in result.polygons)
    assert set(mesh_values(result.attributes[layer.name].data, "value", np.int32)) == {1, 2}
    assert np.array_equal(mesh_values(layer.data, "value", np.int32), labels)
    print("Fragmented face sets guide flow within the target budget")


def check_collinear_border():
    from feature_remesh.detail import build, retriangulate_flat_slivers
    from feature_remesh import marked
    from feature_remesh.surface import indexed_mesh

    # Two consecutive painted edges lie on top of the interior diagonal.
    points = np.array([(0, 0, 1), (1, 0, 1), (2, 0, 1), (1, 1, 1)], dtype=float)
    faces = np.array([(0, 1, 2), (0, 2, 3)], dtype=np.int32)
    borders = np.array([(0, 1), (1, 2)], dtype=np.int32)
    _, kept, _ = retriangulate_flat_slivers(points, faces, np.vstack((borders, (0, 2))))
    assert np.array_equal(kept, faces)
    proxy = indexed_mesh("Straight painted border", points, faces)
    try:
        marked.write_labels(proxy, borders, np.array([1, 2], dtype=np.int32))
        grid = build(proxy, 6, region_rows=True)
        try:
            cells = mesh_values(grid.loops, "vertex_index", np.int32).reshape(-1, 4)
            xyz = mesh_values(grid.vertices, "co", np.float32, 3)
            sides = np.roll(xyz[cells], -1, axis=1) - xyz[cells]
            assert (np.cross(np.roll(sides, 1, axis=1), sides)[:, :, 2] > 0).all()
            pairs, labels = marked.marked_edges(grid)
            assert np.array_equal(np.sort(labels), [1, 1, 2, 2])
            assert np.all(xyz[pairs][:, :, 1] == 0)
            assert np.isclose(mesh_values(grid.polygons, "area", np.float32).sum(), 1)
        finally:
            bpy.data.meshes.remove(grid)
    finally:
        bpy.data.meshes.remove(proxy)

    # The opposite sheet already owns the replacement diagonal (1, 3).
    # A direct flip would put four faces on it. Check both sheets' winding,
    # source parent IDs, and the new closed vertex fan after subdivision.
    closed = np.vstack((faces, [(1, 0, 3), (2, 1, 3)]))
    proxy = indexed_mesh("Occupied diagonal", points, closed)
    try:
        parents = np.arange(4, dtype=np.int32) + 10
        marked.write_labels(proxy, borders, np.array([1, 2], dtype=np.int32))
        grid = build(proxy, 18, region_rows=True, panel_parents=parents)
        try:
            cells = mesh_values(grid.loops, "vertex_index", np.int32).reshape(-1, 4)
            xyz = mesh_values(grid.vertices, "co", np.float32, 3)
            edges = np.roll(xyz[cells], -1, axis=1) - xyz[cells]
            turns = np.cross(np.roll(edges, 1, axis=1), edges)
            assert ((turns * turns.sum(axis=1, keepdims=True)).sum(axis=2) > 0).all()
            assert topology(grid) == topology(proxy)
            assert np.array_equal(np.unique(mesh_values(grid.attributes[".b_remesh_panel_parent"].data,
                                                        "value", np.int32)), parents)
            assert np.array_equal(np.sort(marked.marked_edges(grid)[1]), [1, 1, 2, 2])
        finally:
            bpy.data.meshes.remove(grid)
    finally:
        bpy.data.meshes.remove(proxy)


def check_tracked_corner_fit():
    y, x = np.indices((9, 9), dtype=np.float32)
    points = np.column_stack((0.2 * x.ravel(), y.ravel(), np.zeros(x.size))).astype(np.float32)
    ids = np.arange(x.size, dtype=np.int32).reshape(x.shape)
    cells = np.stack((ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]), axis=-1).reshape(-1, 4)
    center = ids[4, 4]
    wall_x = points[center, 0] + 1.03

    class Sheets:
        def walk(self, points, seeds):
            result = points.copy()
            result[seeds == center, 0] = wall_x
            result[seeds != center, 2] = 0
            return result, seeds.copy()

    original = points.copy()
    triangles = ids.ravel().copy()
    tracker = Sheets()
    straight = planner.bounded_move(points, tracker.walk(points, triangles)[0], cells)
    assert wall_x - straight[center, 0] > 0.75
    fixed = ids[:, 1]
    assert not planner.refit_patch_neighborhoods(points, cells, tracker, triangles, np.r_[fixed, center], 1, [center])
    assert np.array_equal(points, original)
    assert planner.refit_patch_neighborhoods(points, cells, tracker, triangles, fixed, 1, [center])
    assert np.array_equal(points[fixed], original[fixed])
    assert np.array_equal(triangles, ids.ravel())
    assert np.linalg.norm(points - tracker.walk(points, triangles)[0], axis=1).max() <= 0.75
    sides = np.roll(points[cells], -1, axis=1) - points[cells]
    assert (np.cross(np.roll(sides, 1, axis=1), sides)[:, :, 2] > 0).all()


def check_tracked_paint():
    """Compare bulk sampling against the scalar path across a painted UV cut."""
    from mathutils import Matrix
    from feature_remesh.charts import sample_surface
    from feature_remesh.panel_curves import prepare_layers

    source = bpy.data.meshes.new("Painted triangles")
    grid = bpy.data.meshes.new("Paint grid")
    source.from_pydata([(-1, -1, 0), (1, -1, .2), (1, 1, .3), (-1, 1, 0)],
                       [], [(0, 1, 2), (0, 2, 3)])
    rng = np.random.default_rng(42)
    source.uv_layers.new().uv.foreach_set("vector", rng.random(12, dtype=np.float32))
    for domain in ("POINT", "CORNER"):
        for kind in ("BYTE_COLOR", "FLOAT_COLOR"):
            layer = source.color_attributes.new(domain + kind, kind, domain)
            layer.data.foreach_set("color", rng.random(len(layer.data) * 4, dtype=np.float32))
    mask = source.attributes.new(".sculpt_mask", "FLOAT", "POINT")
    mask.data.foreach_set("value", rng.random(4, dtype=np.float32))
    source.normals_split_custom_set([(.3, 0, .954)] * 6)
    source.calc_loop_triangles()

    class Tracker:
        xyz = mesh_values(source.vertices, "co", np.float32, 3)
        tris = mesh_values(source.loop_triangles, "vertices", np.int32, 3)

        @staticmethod
        def walk(points, seeds):
            x, y, _ = points.reshape(-1, 3).T
            return points, (y > x).astype(np.int32)

    y, x = np.indices((33, 33))
    ids = np.arange(x.size).reshape(x.shape)
    faces = np.stack((ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]), -1)
    xyz = np.column_stack((x.ravel() / 16 - 1, y.ravel() / 16 - 1, np.zeros(x.size)))
    grid.from_pydata(xyz.tolist(), [], faces.reshape(-1, 4).tolist())
    prepare_layers(source, grid)
    try:
        for mirror in (None, (0, 1), (0, -1)):
            samples = xyz.copy()
            if mirror:
                samples[:, 0] = mirror[1] * abs(samples[:, 0])
            tracked = Tracker(), Tracker.walk(samples, None)[1]
            fast, reference = grid.copy(), grid.copy()
            try:
                for mesh, transform in ((fast, None), (reference, Matrix.Identity(4))):
                    sample_surface(source, mesh, tracked=tracked, mirror_source=mirror,
                                   to_source=transform, has_groups=False)

                def check(get, prop, width):
                    a, b = (mesh_values(get(m), prop, np.float32, width) for m in (fast, reference))
                    np.testing.assert_array_equal(a, b)

                check(lambda m: m.attributes[".sculpt_mask"].data, "value", 1)
                check(lambda m: m.uv_layers[0].uv, "vector", 2)
                check(lambda m: m.corner_normals, "vector", 3)
                for layer in source.color_attributes:
                    check(lambda m: m.color_attributes[layer.name].data, "color", 4)
            finally:
                bpy.data.meshes.remove(fast)
                bpy.data.meshes.remove(reference)
    finally:
        bpy.data.meshes.remove(grid)
        bpy.data.meshes.remove(source)


def check_shared_panel_curves():
    from feature_remesh.panel_curves import shared_curves

    # Three dense borders join at the origin. Each chain occurs exactly
    # once, regardless of the order or winding of the source edges.
    xyz = [[0, 0, 0]]
    edges, sides = [], []
    for side, direction in enumerate(((1, 0), (-1, 1), (-1, -1))):
        previous = 0
        for t in np.linspace(.025, 2, 80):
            xyz.append([t * direction[0], t * direction[1], 0])
            end = len(xyz) - 1
            edges.append((end, previous) if end % 2 else (previous, end))
            sides.append(((1, 2), (2, 3), (1, 3))[side])
            previous = end
    xyz = np.asarray(xyz)
    order = np.random.default_rng(9).permutation(len(edges))
    joints, curves = shared_curves(xyz, np.asarray(edges)[order], np.asarray(sides)[order], .2, {40})
    assert set(joints) == {0, 40, 80, 160, 240}
    assert len(curves) == 3
    for lines in curves.values():
        assert 2 <= len(lines) <= 8
        assert any(np.array_equal(p, xyz[0]) for line in lines for p in line)
    assert any(np.array_equal(p, xyz[40]) for line in curves[1, 2] for p in line)


def check_oversampled_mirror_cut():
    from feature_remesh.panel_curves import mirror_anchors, simplify_rim

    # A square cut has 400 boundary vertices, four real corners, and a
    # painted border meeting one side. A nearby tiny cut is a separate shell.
    t = np.arange(100) / 100
    zeros, ones = np.zeros_like(t), np.ones_like(t)
    perimeter = np.vstack([np.column_stack((t, zeros)), np.column_stack((ones, t)),
                           np.column_stack((1-t, ones)), np.column_stack((zeros, 1-t))])
    xyz = np.vstack((np.column_stack((np.zeros(len(perimeter)), perimeter)), [1, .5, .5],
                     [[0, 1.01, 0], [0, 1.02, 0], [0, 1.01, .01]]))
    ids = np.arange(400)
    boundary = np.vstack((np.column_stack((ids, np.roll(ids, -1))),
                          [[401, 402], [402, 403], [403, 401]]))
    faces = np.vstack((np.column_stack((boundary[:400], np.full(400, 400))),
                       [401, 402, 403])).astype(np.int32)
    anchors = mirror_anchors(xyz, boundary, [40], .1)
    reduced, parents, mapping = simplify_rim(xyz, faces, boundary, anchors)
    assert np.array_equal(mapping[anchors], anchors)
    assert set([0, 40, 100, 200, 300, 401, 402, 403]).issubset(anchors)
    assert len(reduced) < 40 and np.array_equal(reduced, mapping[faces[parents]])
    assert np.array_equal(reduced[-1], faces[-1])
    edges, uses = planner.edge_table(reduced)
    rim = edges[np.bincount(uses.ravel()) == 1]
    assert np.all(np.unique(rim, return_counts=True)[1] == 2)
    assert np.all(xyz[rim, 0] == 0)


def check_mirror_row_strip():
    from feature_remesh import marked, mirror_rows, surface
    from feature_remesh.panel_curves import mirror_rim

    # A smooth sleeve ends at the mirror cut with seven short rim edges per
    # inboard edge. One marked spoke crosses the sleeve from the cut.
    count, divisions = 12, 7
    angle = np.arange(count) * 2 * np.pi / count
    inside = np.column_stack((np.ones(count), 2 * np.cos(angle), 2 * np.sin(angle)))
    following = np.roll(inside, -1, axis=0)
    t = np.arange(divisions) / divisions
    outer = (
        (1 - t[:, None]) * inside[:, None] + t[:, None] * following[:, None]
    ).reshape(-1, 3)
    outer[:, 0] = 0
    start = len(outer)
    xyz = np.vstack((outer, inside, [1, 0, 0]))
    faces = []
    for j in range(count):
        a, b = start + j, start + (j + 1) % count
        ring = (j * divisions + np.arange(divisions + 1)) % start
        faces.extend((u, v, a) for u, v in zip(ring, ring[1:]))
        faces.extend(((ring[-1], b, a), (a, b, start + count)))
    src = surface.indexed_mesh("Oversampled sleeve", xyz, np.asarray(faces))
    cage = None
    try:
        marked.write_labels(src, np.array([[0, start]]), np.array([1]))
        signature = topology(src)
        cage, parents, preferred = mirror_rows.rebuild_strip(
            src, np.arange(len(faces), dtype=np.int32), 0.45, signature
        )
        assert topology(cage) == signature and len(mirror_rim(cage)) <= 2 * count
        assert len(preferred) >= count // 2 and len(parents) == len(cage.polygons)
        edge, labels = marked.marked_edges(cage)
        coords = mesh_values(cage.vertices, "co", np.float32, 3)
        assert np.array_equal(labels, [1])
        assert np.allclose(coords[edge[0]], xyz[[0, start]]) or np.allclose(
            coords[edge[0]], xyz[[start, 0]]
        )
    finally:
        if cage is not None:
            bpy.data.meshes.remove(cage)
        bpy.data.meshes.remove(src)


def check_mirrored_panel_budget():
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32)
    obj = bpy.context.object
    source = obj.data
    centers = mesh_values(source.polygons, "center", np.float32, 3)
    labels = 1 + ((centers[:, 2] + 1) * 6).astype(np.int32)
    # More painted borders on -X. A one-sided copy should use that side's
    # groups and reflect its UVs, including when the whole mesh is at budget.
    labels[centers[:, 0] > 0] = 99
    source.attributes.new(".sculpt_face_set", "INT", "FACE").data.foreach_set("value", labels)
    scene = bpy.context.scene
    settings = scene.feature_remesh_settings
    settings.face_set_loops = settings.symmetry_x = settings.mirror_one_side = True
    settings.materials = False
    scene.feature_remesh_target = len(labels)
    assert bpy.ops.object.feature_remesh() == {"FINISHED"}
    out = obj.data
    assert out["b_remesh_mirror_source"] == "−X"
    assert out["b_remesh_loop_result"].startswith("Shared panel curves")
    assert topology(out) == topology(source)
    xyz = mesh_values(out.vertices, "co", np.float32, 3)
    a, b = np.split(mesh_values(out.loops, "vertex_index", np.int32).reshape(-1, 4), 2)
    assert np.array_equal(xyz[a] * [-1, 1, 1], xyz[b[:, ::-1]])
    groups = mesh_values(out.attributes[".sculpt_face_set"].data, "value", np.int32)
    assert len(groups) == 2 * len(a) and abs(len(groups) - len(labels)) <= .025 * len(labels)
    assert 99 not in groups and np.array_equal(*np.split(groups, 2))
    left, right = np.split(mesh_values(out.uv_layers.active.uv, "vector", np.float32, 2).reshape(-1, 4, 2), 2)
    assert np.allclose(left, right[:, ::-1], atol=1e-4)

    # A viewport click overrides the old automatic preference for the
    # more heavily painted half, even when only one ID is present there.
    obj.data = source
    obj.feature_remesh_surface = None
    assert bpy.ops.object.feature_remesh(mirror_direction=1) == {"FINISHED"}
    assert obj.data["b_remesh_mirror_source"] == "+X"
    assert np.all(mesh_values(obj.data.attributes[".sculpt_face_set"].data, "value", np.int32) == 99)


def check_panel_cache():
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace
    from feature_remesh.cage_cache import CageCache

    points = np.eye(3, dtype=np.float32)
    triangles = np.array([[0, 1, 2]], dtype=np.int32)
    parents = np.array([3], dtype=np.int32)
    pins = np.array([1], dtype=np.int32)
    marks = SimpleNamespace(pairs=triangles[:, :2], labels=parents)
    with TemporaryDirectory() as folder:
        def key(xyz=points, faces=triangles, ids=parents, edges=marks):
            return CageCache(folder, xyz, faces, ids, edges).path(1, pins)

        cache = CageCache(folder, points, triangles, parents, marks)
        path = key()
        assert path == key(points.copy())
        assert path != key(points + 1)
        assert path != key(faces=triangles[:, ::-1])
        assert path != key(ids=parents + 1)
        assert path != key(edges=SimpleNamespace(pairs=marks.pairs, labels=parents + 1))
        assert path != cache.path(2, pins) and path != cache.path(1, pins + 1)
        mesh = bpy.data.meshes.new("Cache test")
        mesh.from_pydata(points.tolist(), [], triangles.tolist())
        try:
            cache.store(path, mesh)
            loaded = cache.load(path)
            assert loaded is not None
            try:
                assert np.array_equal(mesh_values(loaded.vertices, "co", np.float32, 3), points)
            finally:
                bpy.data.meshes.remove(loaded)
        finally:
            bpy.data.meshes.remove(mesh)


if __name__ == "__main__":
    check_panel_cache()
    run()
    check_junctions()
    check_corner_spacing()
    check_fragmented_face_sets()
    check_collinear_border()
    check_tracked_corner_fit()
    check_tracked_paint()
    check_shared_panel_curves()
    check_oversampled_mirror_cut()
    check_mirror_row_strip()
    check_mirrored_panel_budget()

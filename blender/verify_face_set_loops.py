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
    assert np.array_equal(retriangulate_flat_slivers(points, faces, np.vstack((borders, (0, 2)))), faces)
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


if __name__ == "__main__":
    run()
    check_junctions()
    check_corner_spacing()
    check_fragmented_face_sets()
    check_collinear_border()
    check_tracked_corner_fit()
    check_shared_panel_curves()
    check_mirrored_panel_budget()

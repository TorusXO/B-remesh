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


if __name__ == "__main__":
    run()
    check_junctions()
    check_corner_spacing()

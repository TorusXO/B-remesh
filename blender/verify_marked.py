"""Run with background Blender and the feature_remesh add-on enabled."""

import bpy
import numpy as np
from feature_remesh import mesh_signature
from feature_remesh.surface import mesh_values as values
from feature_remesh.surface import topology


def verify(mirror, bevel_only, *, copy_side=False):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48)
    obj = bpy.context.object
    mesh = obj.data
    xyz = values(mesh.vertices, "co", np.float32, 3)
    pairs = values(mesh.edges, "vertices", np.int32, 2)
    points = xyz[pairs]
    # An open chain with two ends. Mirroring must also work when the user
    # marks only the negative half. Fractional weights must survive copying.
    mask = (np.abs(points[:, :, 2]).max(axis=1) < 1e-5) & (
        points[:, :, 0].max(axis=1) < -0.35
    )
    selected = np.flatnonzero(mask)
    assert len(selected) > 20
    mesh.attributes.new("bevel_weight_edge", "FLOAT", "EDGE")
    before = mesh_signature(mesh)
    for i in selected:
        mesh.attributes["bevel_weight_edge"].data[int(i)].value = 0.625
    assert mesh_signature(mesh) != before
    if not bevel_only:
        mesh.attributes.new("crease_edge", "FLOAT", "EDGE")
        for i in selected:
            edge = mesh.edges[int(i)]
            edge.use_seam = True
            edge.use_edge_sharp = True
            mesh.attributes["crease_edge"].data[int(i)].value = 0.375

    if copy_side:
        # The opposite side has a mark with no exact mirrored source edge.
        # An explicit one-sided copy uses the more heavily marked negative side.
        opposite = int(np.flatnonzero((points[:, :, 0] > 0.5).all(axis=1))[0])
        mesh.vertices[int(pairs[opposite, 0])].co.z += 0.011
        mesh.edges[opposite].use_seam = True
        mesh.attributes["bevel_weight_edge"].data[opposite].value = 0.25
        mesh.update()

    scene = bpy.context.scene
    scene.feature_remesh_target = 2048
    scene.feature_remesh_settings.symmetry_x = mirror
    scene.feature_remesh_settings.mirror_one_side = copy_side
    scene.feature_remesh_settings.plan_rows = True
    scene.feature_remesh_settings.follow_contours = True
    scene.feature_remesh_settings.hide_input = True
    assert bpy.ops.object.feature_remesh() == {"FINISHED"}
    out = obj.data
    assert topology(out) == topology(mesh)
    assert abs(len(out.polygons) - 2048) <= 52
    co = values(out.vertices, "co", np.float32, 3)
    edges = values(out.edges, "vertices", np.int32, 2)
    flags = values(out.attributes["bevel_weight_edge"].data, "value", np.float32)
    assert set(np.unique(flags)) == {0.0, 0.625}
    children = co[edges[flags > 0]]
    crease = out.attributes.get("crease_edge")
    if bevel_only:
        assert crease is None or not np.any(values(crease.data, "value", np.float32))
    else:
        assert np.all(values(crease.data, "value", np.float32)[flags > 0] == 0.375)
        assert np.all(values(out.edges, "use_seam", np.bool_)[flags > 0])
        assert np.all(values(out.edges, "use_edge_sharp", np.bool_)[flags > 0])
    for a, b in points[selected]:
        vec = b - a
        t = ((children - a) @ vec) / (vec @ vec)
        distance = np.linalg.norm(children - a - t[:, :, None] * vec, axis=2)
        on = (
            (distance < 1.0e-5).all(axis=1)
            & (t.min(axis=1) > -1e-4)
            & (t.max(axis=1) < 1.0001)
        )
        intervals = np.sort(t[on], axis=1)
        intervals = intervals[np.argsort(intervals[:, 0])]
        assert (
            len(intervals)
            and abs(intervals[0, 0]) < 1e-4
            and abs(intervals[-1, 1] - 1) < 1e-4
        )
        assert np.allclose(intervals[:-1, 1], intervals[1:, 0], atol=1e-4)
    if mirror:
        faces = values(out.loops, "vertex_index", np.int32).reshape(-1, 4)
        a, b = np.split(faces, 2)
        assert np.array_equal(co[a] * np.array([-1, 1, 1]), co[b[:, ::-1]])
    print(
        "Marked path verified",
        len(selected),
        "source edges",
        len(children),
        "output edges",
        len(out.polygons),
        "quads",
        flush=True,
    )
    bpy.data.objects.remove(obj, do_unlink=True)


verify(False, True)
verify(True, False)

verify(True, False, copy_side=True)


def verify_region_only(materials):
    from feature_remesh.surface import edge_marks

    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4)
    obj = bpy.context.object
    mesh = obj.data
    name = "material_index" if materials else ".sculpt_face_set"
    if materials:
        for label in ("Upper", "Lower"):
            mesh.materials.append(bpy.data.materials.new(label))
    centers = values(mesh.polygons, "center", np.float32, 3)
    ids = (centers[:, 2] > 0.17 + 0.25 * centers[:, 0]).astype(np.int32)
    layer = mesh.attributes.get(name) or mesh.attributes.new(name, "INT", "FACE")
    layer.data.foreach_set("value", ids if materials else ids + 1)
    assert edge_marks(mesh, False) is None
    source = edge_marks(mesh, False, [name]).source_xyz

    scene = bpy.context.scene
    scene.feature_remesh_settings.symmetry_x = False
    scene.feature_remesh_settings.materials = materials
    scene.feature_remesh_target = 1200
    assert bpy.ops.object.feature_remesh() == {"FINISHED"}
    result = obj.data
    assert all(f.loop_total == 4 for f in result.polygons)
    assert topology(result) == topology(mesh)
    children = edge_marks(result, False, [name]).source_xyz
    # The actual label transition on the output must cover every source
    # segment, and every output transition must belong to such a segment.
    matched = np.zeros(len(children), dtype=bool)
    for a, b in source:
        direction = b - a
        t = ((children - a) @ direction) / (direction @ direction)
        offset = children - a - t.clip(0, 1)[:, :, None] * direction
        on = (np.linalg.norm(offset, axis=2) < 1e-5).all(axis=1)
        matched |= on
        intervals = np.sort(t[on], axis=1)
        intervals = intervals[np.argsort(intervals[:, 0])]
        assert len(intervals) and np.isclose(intervals[0, 0], 0, atol=1e-5)
        assert np.isclose(intervals[-1, 1], 1, atol=1e-5)
        assert np.allclose(intervals[:-1, 1], intervals[1:, 0], atol=1e-5)
    assert matched.all()
    bpy.data.objects.remove(obj, do_unlink=True)


verify_region_only(False)
verify_region_only(True)

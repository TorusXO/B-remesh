"""Edit-mode seam repair on partial selections and non-manifold junctions."""

import bpy
import bmesh


def open_box(offset):
    points = [(x + offset, y, z) for z in (0, 1) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))]
    faces = [(3, 2, 1, 0)]
    for i in range(4):
        j = (i + 1) % 4
        faces.append((i, j, j + 4, i + 4))
    return points, faces


def fixture(vertices, faces):
    if bpy.context.mode == "EDIT_MESH":
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    mesh = bpy.data.meshes.new("Seam")
    mesh.from_pydata(vertices, [], faces)
    mesh.uv_layers.new()
    mesh.attributes.new(".sculpt_face_set", "INT", "FACE")
    for face in mesh.polygons:
        mesh.attributes[".sculpt_face_set"].data[face.index].value = 17
    obj = bpy.data.objects.new("Seam", mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    assert bpy.ops.mesh.feature_seam_issues() == {"FINISHED"}
    return bmesh.from_edit_mesh(mesh)


points, walls = open_box(0)
other_points, other_walls = open_box(3)
bm = fixture(points + other_points, walls + [tuple(i + 8 for i in face) for face in other_walls])
assert sum(e.select for e in bm.edges) == 8
bpy.ops.mesh.select_all(action="DESELECT")
next(e for e in bm.edges if e.is_boundary and e.verts[0].co.x < 2).select_set(True)
repair = bpy.ops.mesh.feature_repair_seam
assert repair(max_edges=3) == {"CANCELLED"}
assert repair(max_edges=4) == {"FINISHED"}
assert sum(e.is_boundary for e in bm.edges) == 4
assert all(e.is_contiguous or e.is_boundary and e.verts[0].co.x >= 3 for e in bm.edges)
assert all(f[bm.faces.layers.int[".sculpt_face_set"]] == 17 for f in bm.faces)

# A loose third face along the bottom rim should be removed only on request.
bm = fixture(points + [(0, -1, 0)], walls + [(0, 1, 8)])
assert bpy.ops.mesh.feature_seam_issues(kind="BRANCH") == {"FINISHED"}
assert sum(e.select for e in bm.edges) == 1
assert repair(trim=False) == {"CANCELLED"}
assert len(bm.faces) == 6
assert repair(trim=True) == {"FINISHED"}
assert len(bm.faces) == 5 and len(bm.verts) == 8
assert sum(e.is_boundary for e in bm.edges) == 4
assert all(e.is_manifold or e.is_boundary for e in bm.edges)
assert bpy.ops.mesh.feature_seam_issues(kind="OPEN") == {"FINISHED"}
assert repair(trim=False) == {"FINISHED"}
assert all(e.is_contiguous for e in bm.edges)
assert all(v.is_manifold for v in bm.verts)


# Two tetrahedra touch at one point. Every edge is incident to two faces.
points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1),
          (-1, 0, 0), (0, -1, 0), (0, 0, -1)]
tetra = [(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)]
other = [tuple(i + 3 if i else 0 for i in reversed(face)) for face in tetra]
bm = fixture(points, tetra + other)
assert all(e.is_manifold for e in bm.edges)
assert sum(e.select for e in bm.edges) == 6
assert repair() == {"FINISHED"}
assert len(bm.verts) == 8 and len(bm.faces) == 8
assert all(v.is_manifold for v in bm.verts)
assert sum(v.co.length == 0 for v in bm.verts) == 2
assert bpy.ops.mesh.feature_seam_issues(kind="PINCH") == {"FINISHED"}
assert not any(e.select for e in bm.edges)
print("Seam verification passed")

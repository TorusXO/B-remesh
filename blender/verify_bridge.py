"""Exercise the installed add-on in a fresh Blender background process."""

import sys

import bmesh
import bpy
from feature_remesh.bridge import GUIDE


def surface(case):
    mesh = bpy.data.meshes.new(case)
    mesh.from_pydata(
        [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2), (0, 2, 3)]
    )
    mesh.update()
    obj = bpy.data.objects.new(case, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location.x = 2.5
    obj.vertex_groups.new(name="Corner").add([0], 0.75, "REPLACE")
    mesh.materials.append(bpy.data.materials.new(case))
    uv = mesh.uv_layers.new(name="Paint")
    for loop in mesh.loops:
        uv.uv[loop.index].vector = mesh.vertices[loop.vertex_index].co.xy
    for other in bpy.context.selected_objects:
        other.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    return obj


def mark_diagonal(obj, kind, clear=False):
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.context.tool_settings.mesh_select_mode = (False, True, False)
    bpy.ops.mesh.select_all(action="DESELECT")
    bm = bmesh.from_edit_mesh(obj.data)
    diagonal = next(e for e in bm.edges if {v.index for v in e.verts} == {0, 2})
    diagonal.select_set(True)
    bmesh.update_edit_mesh(obj.data)
    assert bpy.ops.mesh.feature_remesh_mark(kind=kind, clear=clear) == {"FINISHED"}
    bpy.ops.object.mode_set(mode="OBJECT")


def verify(case, expected, editor=False):
    obj = surface(case)
    mesh = obj.data
    mesh.use_fake_user = (
        True  # Keep a reference for comparing original attribute values.
    )
    object_count = len(bpy.context.scene.objects)
    if case == "material":
        mesh.materials.append(bpy.data.materials.new("Border"))
        mesh.polygons[1].material_index = 1
    if case in {"CREASE", "GUIDE", "clear"}:
        if case == "clear":
            for kind in ("CREASE", "GUIDE"):
                mark_diagonal(obj, kind)
                mark_diagonal(obj, kind, clear=True)
        else:
            mark_diagonal(obj, case)
    if case == "uv":
        mesh.uv_layers.active.uv[3].vector = (0.5, 0.5)
    if case == "seam":
        next(e for e in mesh.edges if set(e.vertices) == {0, 2}).use_seam = True
    status = bpy.ops.object.feature_remesh(editor=editor)
    if case == "cancel":
        assert (
            status == {"CANCELLED"}
            and bpy.context.active_object == obj
            and not obj.hide_get()
        )
        return
    assert status == {"FINISHED"}
    result = bpy.context.active_object
    assert result == obj and not obj.hide_get() and result.select_get()
    assert len(bpy.context.scene.objects) == object_count
    assert len(mesh.polygons) == 2 and len(result.data.polygons) == expected, case
    assert (
        result.data.materials[0] == mesh.materials[0]
        and result.location == obj.location
    )
    assert result.vertex_groups["Corner"].weight(0) == 0.75
    if expected == 1:
        assert result.data != mesh
        assert len(result.data.polygons[0].vertices) == 4
        for loop in result.data.loops:
            assert (
                result.data.uv_layers["Paint"].uv[loop.index].vector
                == mesh.vertices[loop.vertex_index].co.xy
            )
    else:
        assert result.data == mesh
    if case in {"CREASE", "GUIDE"}:
        edge = next(e for e in result.data.edges if set(e.vertices) == {0, 2})
        assert (
            result.data.attributes["crease_edge" if case == "CREASE" else GUIDE]
            .data[edge.index]
            .value
        )


def verify_cube(editor=False):
    bpy.ops.mesh.primitive_cube_add()
    source = bpy.context.object
    mesh = source.data
    mesh.use_fake_user = True
    settings = bpy.context.scene.feature_remesh_settings
    bpy.ops.scene.feature_remesh_reset()
    assert bpy.context.scene.feature_remesh_target == 5000
    mesh.materials.append(bpy.data.materials.new("Cube side"))
    mesh.materials.append(bpy.data.materials.new("Cube top"))
    mesh.polygons[0].material_index = 1
    mesh.attributes.new("crease_edge", "FLOAT", "EDGE").data[0].value = 0.75
    mesh.attributes.new(GUIDE, "BOOLEAN", "EDGE").data[0].value = True
    mesh.edges[0].use_seam = True
    source.vertex_groups.new(name="Weighted").add(list(range(8)), 0.5, "REPLACE")
    assert bpy.ops.object.feature_remesh(editor=editor) == {"FINISHED"}
    result = bpy.context.active_object.data
    assert len(mesh.polygons) == 6 and len(result.polygons) == 5000
    assert len(result.vertices) == 5002 and len(result.edges) == 10000
    assert all(len(p.vertices) == 4 and p.area > 0 for p in result.polygons)
    assert all(abs(max(abs(x) for x in v.co) - 1) < 1e-5 for v in result.vertices)
    assert all(abs(p.normal.dot(p.center) - 1) < 1e-5 for p in result.polygons)
    uses = [0] * len(result.edges)
    for loop in result.loops:
        uses[loop.edge_index] += 1
    assert set(uses) == {2}
    assert 0 < sum(p.material_index for p in result.polygons) < 5000
    assert all(
        v.groups and abs(v.groups[0].weight - 0.5) < 1e-5 for v in result.vertices
    )
    guides = {
        e.index for e in result.edges if result.attributes[GUIDE].data[e.index].value
    }
    assert len(guides) > 1
    assert guides == {e.index for e in result.edges if e.use_seam}
    assert guides == {
        e.index
        for e in result.edges
        if result.attributes["crease_edge"].data[e.index].value == 0.75
    }
    uv = result.uv_layers.active
    assert uv and all(
        (uv.uv[p.loop_start].vector - uv.uv[p.loop_start + 1].vector).length > 1e-6
        for p in result.polygons
    )
    print(
        "Cube verified: 5000 quads, 5002 vertices, 10000 manifold edges; bounds, UVs, weights, material and marked edges preserved."
    )


def verify_repeated_and_painted():
    bpy.ops.mesh.primitive_cube_add()
    obj = bpy.context.object
    before_objects = len(bpy.context.scene.objects)
    before_meshes = len(bpy.data.meshes)
    for target in (5000, 1000, 5000):
        bpy.context.scene.feature_remesh_target = target
        assert bpy.ops.object.feature_remesh() == {"FINISHED"}
        assert bpy.context.object == obj and len(obj.data.polygons) == target
        assert (
            len(bpy.context.scene.objects) == before_objects
            and len(bpy.data.meshes) == before_meshes
        )
    ids = obj.data.attributes.new(".sculpt_face_set", "INT", "FACE")
    for f, row in zip(obj.data.polygons, ids.data):
        x, y, z = f.center
        row.value = (
            2
            if z > 0.99 and ((x - 0.08) / 0.48) ** 2 + ((y + 0.03) / 0.36) ** 2 < 1
            else 1
        )
    bpy.context.scene.feature_remesh_target = 200
    bpy.ops.object.mode_set(mode="SCULPT")
    assert (
        bpy.ops.object.feature_remesh() == {"FINISHED"} and bpy.context.mode == "SCULPT"
    )
    bpy.ops.object.mode_set(mode="OBJECT")
    count = len(obj.data.polygons)
    assert abs(count - 200) <= 10 and all(
        len(f.vertices) == 4 and f.area > 0 for f in obj.data.polygons
    )
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        layer = bm.faces.layers.int[".sculpt_face_set"]
        assert all(e.is_manifold for e in bm.edges)
        border = [e for e in bm.edges if len({f[layer] for f in e.link_faces}) == 2]
        vertices = {v for e in border for v in e.verts}
        assert len(vertices) >= 8 and len(vertices) == len(border)
        assert all(sum(e in border for e in v.link_edges) == 2 for v in vertices)
        # Across each painted border edge, both incident quads have an opposite
        # edge in the neighboring ring and positive area on the original top plane.
        assert all(
            len(e.link_faces) == 2 and all(f.normal.z > 0.999 for f in e.link_faces)
            for e in border
        )
        assert all(abs(v.co.z - 1) < 1e-5 for v in vertices)
        assert (
            sum(
                abs((e.verts[0].co - e.verts[1].co).normalized().x) > 0.1
                and abs((e.verts[0].co - e.verts[1].co).normalized().y) > 0.1
                for e in border
            )
            > len(border) // 2
        )
    finally:
        bm.free()
    assert (
        len(bpy.context.scene.objects) == before_objects
        and len(bpy.data.meshes) == before_meshes
    )
    print(
        f"Repeated 5000 → 1000 → 5000 on one object. Sculpt island → {count} quads, {len(border)} two-sided boundary edges."
    )


def verify_dense_painted_patch(*, materials, relief=False):
    """The 151-face stair-step that folded at the 5,000-quad target."""
    bpy.ops.mesh.primitive_cube_add()
    obj = bpy.context.object
    mesh = obj.data
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=31, use_grid_fill=True)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    assert len(mesh.polygons) == 6144
    spans = [
        (13, 18),
        (10, 19),
        (9, 21),
        (8, 21),
        (8, 21),
        (8, 21),
        (8, 21),
        (9, 21),
        (9, 21),
        (9, 21),
        (10, 21),
        (11, 20),
        (15, 19),
    ]
    if materials:
        mesh.materials.append(bpy.data.materials.new("Outer region"))
        mesh.materials.append(bpy.data.materials.new("Painted region"))
    else:
        labels = mesh.attributes.new(".sculpt_face_set", "INT", "FACE")
    area = 0.0
    for f in mesh.polygons:
        x, y, z = f.center
        col, row = round((x + 1) * 16 - 0.5), round((y + 1) * 16 - 0.5) - 9
        inside = (
            z > 0.99 and 0 <= row < len(spans) and spans[row][0] <= col <= spans[row][1]
        )
        if materials:
            f.material_index = int(inside)
        else:
            labels.data[f.index].value = 1 + int(inside)
        if inside:
            area += f.area
    assert abs(area - 151 / 256) < 1e-6
    if relief:
        for vertex in mesh.vertices:
            x, y, z = vertex.co
            if z == 1:
                vertex.co.z += (
                    # The crest exceeds the angular chart cut and ends inside the patch.
                    0.20 * max(0, 1 - abs(x) / 0.18) * max(0, 1 - abs(y) / 0.30)
                )
        mesh.update()
    bpy.context.scene.feature_remesh_target = 5000
    bpy.context.scene.feature_remesh_settings.normals = not relief
    assert bpy.ops.object.feature_remesh() == {"FINISHED"}
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        assert bpy.context.object == obj and len(bm.faces) == 5000
        layer = bm.faces.layers.int.get(".sculpt_face_set")

        def painted(f):
            return f.material_index == 1 if materials else f[layer] == 2

        if relief:
            assert max(v.co.z for v in bm.verts) > 1.195
            assert all(min(e.calc_length() for e in f.edges) > 0 for f in bm.faces)
        assert (
            abs(
                sum(f.calc_area() * f.normal.z for f in bm.faces if painted(f)) / area
                - 1
            )
            < 0.01
        )
        assert all(e.is_manifold for e in bm.edges)
        for f in bm.faces:
            assert len(f.verts) == 4 and all(
                (v.co - f.verts[i - 1].co)
                .cross(f.verts[(i + 1) % 4].co - v.co)
                .dot(f.normal)
                > 0
                for i, v in enumerate(f.verts)
            )
        border = {e for e in bm.edges if len({painted(f) for f in e.link_faces}) == 2}
        vertices = {v for e in border for v in e.verts}
        assert len(border) == len(vertices) > 20
        for v in vertices:
            dirs = [e.other_vert(v).co - v.co for e in v.link_edges if e in border]
            assert len(dirs) == 2 and dirs[0].angle(dirs[1]) > 2.5
    finally:
        bm.free()
    print(
        "Painted-region regression passed using",
        "material IDs" if materials else "sculpt face sets",
    )


def verify_region_junctions():
    bpy.ops.mesh.primitive_torus_add(major_segments=32, minor_segments=16)
    obj = bpy.context.object
    initial_objects = set(bpy.context.scene.objects)
    mesh = obj.data
    labels = mesh.attributes.new(".sculpt_face_set", "INT", "FACE")
    for face in mesh.polygons:
        labels.data[face.index].value = (
            1 if face.center.z > 0.05 else 2 if face.center.x > 0 else 3
        )
    crease = mesh.attributes.new("crease_edge", "FLOAT", "EDGE")
    edge = max(mesh.edges, key=lambda e: sum(mesh.vertices[i].co.z for i in e.vertices))
    crease.data[edge.index].value = 0.75
    endpoints = [mesh.vertices[i].co.copy() for i in edge.vertices]

    def check_surface():
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            assert all(e.is_manifold for e in bm.edges)
            assert all(len(f.verts) == 4 for f in bm.faces)
            layer = bm.faces.layers.int[".sculpt_face_set"]
            assert {f[layer] for f in bm.faces} == {1, 2, 3}
            junctions = [
                v for v in bm.verts if len({f[layer] for f in v.link_faces}) == 3
            ]
            crease = bm.edges.layers.float["crease_edge"]
            marked = [e for e in bm.edges if abs(e[crease] - 0.75) < 1e-5]
            assert all(
                any((v.co - end).length < 1e-5 for e in marked for v in e.verts)
                for end in endpoints
            )
            assert (
                abs(
                    sum(e.calc_length() for e in marked)
                    - (endpoints[0] - endpoints[1]).length
                )
                < 1e-5
            )
            return sorted(tuple(round(x, 5) for x in v.co) for v in junctions)
        finally:
            bm.free()

    junctions = check_surface()
    assert len(junctions) >= 2
    scene = bpy.context.scene
    scene.feature_remesh_settings.normals = False
    scene.feature_remesh_settings.adapt_count = True
    counts = []
    for target in (800, 480):
        scene.feature_remesh_target = target
        assert bpy.ops.object.feature_remesh() == {"FINISHED"}
        assert bpy.context.object == obj and set(scene.objects) == initial_objects
        assert check_surface() == junctions
        counts.append(len(obj.data.polygons))
    assert counts[0] > 512 and counts[1] < counts[0]
    print(
        f"Curved face-set network with a marked crease: 512 -> {counts[0]} -> {counts[1]} quads"
    )


def verify_border_first_grid():
    from collections import Counter
    from math import sin
    from statistics import median

    bpy.ops.mesh.primitive_cube_add()
    obj = bpy.context.object
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=11, use_grid_fill=True)
    for v in bm.verts:
        v.co.normalize()
    bm.to_mesh(obj.data)
    bm.free()
    mesh = obj.data
    mesh.update()
    for layer in list(mesh.uv_layers):
        mesh.uv_layers.remove(layer)
    labels = mesh.attributes.new(".sculpt_face_set", "INT", "FACE")
    for f in mesh.polygons:
        x, y, z = f.center
        labels.data[f.index].value = (
            1 if z > 0.28 * sin(3 * x + 2 * y) else 2 if x + 0.3 * y > 0 else 3
        )

    def flow(mesh):
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            label = bm.faces.layers.int[".sculpt_face_set"]
            regular = []
            for v in bm.verts:
                counts = Counter(f[label] for f in v.link_faces)
                if len(counts) == 2:
                    regular.append(sorted(counts.values()) == [2, 2])
            aspects = []
            for f in bm.faces:
                lengths = [e.calc_length() for e in f.edges]
                aspects.append(max(lengths) / min(lengths))
            assert all(len(f.verts) == 4 for f in bm.faces)
            assert all(e.is_manifold for e in bm.edges)
            return sum(regular) / len(regular), median(aspects)
        finally:
            bm.free()

    original = len(mesh.polygons)
    old_flow, _ = flow(mesh)
    settings = bpy.context.scene.feature_remesh_settings
    settings.normals = False
    settings.hard_edges = True
    bpy.context.scene.feature_remesh_target = original
    assert bpy.ops.object.feature_remesh() == {"FINISHED"}
    fraction, aspect = flow(obj.data)
    print(
        f"Equal-count painted sphere: border continuation {old_flow:.2f} -> {fraction:.2f}, median aspect {aspect:.2f}"
    )
    assert fraction > 0.85 and fraction > old_flow + 0.15 and aspect < 2
    assert obj.feature_remesh_surface == mesh
    # An edit in the delivered mesh becomes the new source for the next run.
    fresh = obj.data
    labels = fresh.attributes[".sculpt_face_set"]
    for entry in labels.data:
        if entry.value == 3:
            entry.value = 4
    assert bpy.ops.object.feature_remesh() == {"FINISHED"}
    assert obj.feature_remesh_surface == fresh
    assert {r.value for r in obj.data.attributes[".sculpt_face_set"].data} == {1, 2, 4}


def verify_painted_uv_constraints():
    from collections import defaultdict
    from feature_remesh.patch_layout import uv_boundaries

    mesh = bpy.data.meshes.new("Painted UV test")
    try:
        mesh.from_pydata(
            [(x, y, 0) for y in range(4) for x in range(4)],
            [],
            [(i, i + 1, i + 5, i + 4) for i in (0, 1, 2, 4, 5, 6, 8, 9, 10)],
        )
        mesh.update()
        uv = mesh.uv_layers.new()
        uses = defaultdict(list)
        for face in mesh.polygons:
            corners = list(face.loop_indices)
            for l, r in zip(corners, corners[1:] + corners[:1]):
                loop = mesh.loops[l]
                uv.uv[l].vector = mesh.vertices[loop.vertex_index].co.xy
                uses[loop.edge_index].append((face.index, l, r))
        # A small discrepancy at one corner still connects through the other faces.
        center = next(
            l for l in mesh.polygons[4].loop_indices if mesh.loops[l].vertex_index == 5
        )
        uv.uv[center].vector.x += 0.0002
        assert not uv_boundaries(mesh, uses)
        uv.uv[center].vector.x += 0.2
        assert len(uv_boundaries(mesh, uses)) == 2
        uv.uv[center].vector.x = 1
        # Translating the whole right-hand island by the same small amount
        # separates two charts. All edges of the split must survive.
        for i in (2, 5, 8):
            for l in mesh.polygons[i].loop_indices:
                uv.uv[l].vector.x += 0.0002
        cuts = uv_boundaries(mesh, uses)
        assert len(cuts) == 3
        seam = next(
            e for e in mesh.edges if e.index not in cuts and len(uses[e.index]) == 2
        )
        seam.use_seam = True
        assert seam.index in uv_boundaries(mesh, uses)
    finally:
        bpy.data.meshes.remove(mesh)


def verify_adaptive_painted_spacing():
    # Two painted strips share a straight row. Across that row both strips
    # pass from a flat plane to a rounded shoulder and back to a flat plane.
    from math import cos, sin, pi
    from statistics import median
    from feature_remesh.patch_layout import space_interior

    source = bpy.data.meshes.new("Painted shoulder")
    columns, rows = 36, 16
    step = pi / 24
    points = []
    for y in range(rows + 1):
        for x in range(columns + 1):
            angle = min(12, max(0, x - 12)) * step
            px = min(0, x - 12) * step + sin(angle)
            pz = 1 - cos(angle) + max(0, x - 24) * step
            points.append((px, y * step, pz))
    faces = []
    for y in range(rows):
        for x in range(columns):
            i = y * (columns + 1) + x
            faces.append((i, i + 1, i + columns + 2, i + columns + 1))
    try:
        source.from_pydata(points, [], faces)
        source.update()
        sets = source.attributes.new(".sculpt_face_set", "INT", "FACE")
        for f in source.polygons:
            sets.data[f.index].value = 1 + int(f.index // columns >= rows // 2)
        tag = ".b_remesh_constraint"
        locks = source.attributes.new(tag, "BOOLEAN", "EDGE")
        for edge in source.edges:
            xy = [divmod(i, columns + 1) for i in edge.vertices]
            locks.data[edge.index].value = any(
                all(v[k] == limit for v in xy)
                for k, limit in ((0, 0), (0, rows), (1, 0), (1, columns))
            )
        measures = []
        for setting in (15, 85):
            result = source.copy()
            try:
                space_interior(result, source, tag, setting)
                areas = [f.area for f in result.polygons]
                curved = [a for i, a in enumerate(areas) if 15 <= i % columns < 21]
                flat = [
                    a
                    for i, a in enumerate(areas)
                    if i % columns < 9 or i % columns >= 27
                ]
                measures.append((median(curved), median(flat)))
                for x in range(columns + 1):
                    i = (rows // 2) * (columns + 1) + x
                    assert (result.vertices[i].co - source.vertices[i].co).length < 1e-7
            finally:
                bpy.data.meshes.remove(result)
        assert measures[1][0] < 0.98 * measures[0][0], measures
        assert measures[1][1] > 1.02 * measures[0][1], measures
    finally:
        bpy.data.meshes.remove(source)


def verify_target_transitions():
    from feature_remesh import check_output_count

    check_output_count(20007, 20000, 20007, True)
    check_output_count(20007, 5000, 5000, True)
    for current, target, result in ((5000, 5000, 14583), (20000, 5000, 20000)):
        try:
            check_output_count(current, target, result, True)
        except ValueError:
            continue
        raise AssertionError(f"Accepted {result} faces for target {target}")


def verify_circular_rows():
    from math import cos, sin, tau
    from mathutils import Vector, Quaternion
    from feature_remesh.patch_layout import make_layout
    import numpy as np

    # A tilted ring with four material sectors on the end and two painted
    # wall regions exercises shared border counts independently of world up.
    rotation = Quaternion(Vector((1, 2, 0)), 0.72)
    axis = rotation @ Vector((0, 0, 1))
    segments = 32
    profile = [(0.45, 0), (0.7, 0), (1, 0), (1, 0.35), (1, 0.7), (1, 1)]
    vertices = [
        rotation @ Vector((r * cos(tau * i / segments), r * sin(tau * i / segments), z))
        for r, z in profile
        for i in range(segments)
    ]
    faces = []
    for band in range(len(profile) - 1):
        for i in range(segments):
            j = (i + 1) % segments
            faces.append(
                tuple(
                    k * segments + n
                    for k, n in ((band, i), (band, j), (band + 1, j), (band + 1, i))
                )
            )
    mesh = bpy.data.meshes.new("Tilted ring and wall")
    try:
        mesh.from_pydata(vertices, [], faces)
        mesh.update()
        paint = mesh.attributes.new(".sculpt_face_set", "INT", "FACE")
        for face in mesh.polygons:
            band, i = divmod(face.index, segments)
            face.material_index = i // 8
            paint.data[face.index].value = 1 if band < 2 else 2 + i // 16
        options = bpy.context.scene.feature_remesh_settings
        options.materials = True
        points, cells, parents, _ = make_layout(mesh, options, 384)
        assert all(len(set(cell)) == 4 for cell in cells)
        rows = []
        for cell, parent in zip(cells, parents):
            if parent // segments < 2:
                continue
            p = np.asarray([points[i] for i in cell])
            dz = np.abs((np.roll(p, -1, axis=0) - p) @ axis)
            rows.append(min(max(dz[0], dz[2]), max(dz[1], dz[3])))
        assert len(rows) > 32 and np.percentile(rows, 90) < 1e-5
    finally:
        bpy.data.meshes.remove(mesh)


def verify_cap_axes():
    from math import radians
    import numpy as np
    from mathutils import Matrix
    from feature_remesh.caps import align_caps, cap_grid

    # An obliquely gridded disk on a shallow curved sheet with a round rim.
    size = 5
    points = [(x - 2, y - 2) for y in range(size) for x in range(size)]
    grid = np.arange(size * size).reshape(size, size)
    inner = list(
        np.concatenate((grid[0, :-1], grid[:-1, -1], grid[-1, :0:-1], grid[:0:-1, 0]))
    )
    boundary = np.array(points)[inner]
    outer = list(range(len(points), len(points) + len(inner)))
    points.extend(boundary * 4 / np.linalg.norm(boundary, axis=1)[:, None])
    faces = [
        (grid[y, x], grid[y, x + 1], grid[y + 1, x + 1], grid[y + 1, x])
        for y in range(size - 1)
        for x in range(size - 1)
    ]
    faces.extend(
        (a, b, inner[(i + 1) % len(inner)], inner[i])
        for i, (a, b) in enumerate(zip(outer, outer[1:] + outer[:1]))
    )
    xy = np.array(points) @ np.array(Matrix.Rotation(radians(10), 2)).T
    xyz = np.column_stack((xy, 0.025 * (xy**2).sum(axis=1)))
    source = bpy.data.meshes.new("Painted end cap")
    try:
        source.from_pydata(xyz.tolist(), [], faces)
        source.update()
        for frame in (
            np.eye(3),
            np.array(Matrix.Rotation(radians(-27), 3, "Z")) @ np.diag([1.1, 0.85, 1.4]),
        ):
            result = source.copy()
            try:
                align_caps(result, source, frame)
                out = np.array([v.co[:] for v in result.vertices])
                rings, rows = cap_grid([tuple(p.vertices) for p in result.polygons])
                assert np.allclose(out[rings[0]], xyz[rings[0]], rtol=0, atol=3e-7)
                core = (out[rows] @ frame.T)[:, :, :2]
                for dim in (0, 1):
                    assert np.abs(np.diff(core, axis=dim)).min(axis=2).max() < 1e-5
            finally:
                bpy.data.meshes.remove(result)
    finally:
        bpy.data.meshes.remove(source)


if "--cube-editor" in sys.argv:
    verify_cube(editor=True)
elif "--editor" in sys.argv:
    bpy.context.scene.feature_remesh_target = 1
    verify("send", 1, editor=True)
    verify("cancel", 2, editor=True)
else:
    verify_cube()
    verify_repeated_and_painted()
    verify_dense_painted_patch(materials=False)
    verify_dense_painted_patch(materials=True)
    verify_dense_painted_patch(materials=False, relief=True)
    verify_region_junctions()
    verify_border_first_grid()
    verify_painted_uv_constraints()
    verify_adaptive_painted_spacing()
    verify_target_transitions()
    verify_circular_rows()
    verify_cap_axes()
    bpy.context.scene.feature_remesh_target = 1
    for case, expected in (
        ("pair", 1),
        ("material", 2),
        ("CREASE", 2),
        ("GUIDE", 2),
        ("clear", 1),
        ("uv", 2),
        ("seam", 2),
    ):
        verify(case, expected)
print("B-remesh Blender integration passed")

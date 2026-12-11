"""Run with blender -b --factory-startup --python-exit-code 1 --python verify.py."""

import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extension as addon
from extension.surface import Surface, face_sets, read


def ribbon(n, triangles, noise=0):
    # Two broad curved panels, a convex fillet, a third panel and a concave fillet.
    steps = (3*n, n, 3*n, n, 3*n)
    widths = (1.2, .24, 1.2, .24, 1.2)
    bends = (-.075, -.85, -.075, .85, -.075)
    tangent = x = z = 0
    profile = [(x, z)]
    expected = []
    rng = np.random.default_rng(2026)
    for label, (count, width, bend) in enumerate(zip(steps, widths, bends)):
        for _ in range(count):
            mid = tangent + bend / (2*count)
            x += math.cos(mid) * width / count
            z += math.sin(mid) * width / count
            tangent += bend / count
            profile.append((x, z))
            expected.extend([label] * n * (2 if triangles else 1))
    verts = [(x, j*.3/n, z + rng.normal(0, noise)) for x,z in profile for j in range(n+1)]
    faces = []
    for i in range(len(profile)-1):
        for j in range(n):
            a = i*(n+1)+j
            quad = (a, a+n+1, a+n+2, a+1)
            if triangles:
                faces.extend([(quad[0],quad[1],quad[2]), (quad[0],quad[2],quad[3])])
            else:
                faces.append(quad)
    mesh = bpy.data.meshes.new("Ribbon")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new("Ribbon", mesh)
    bpy.context.collection.objects.link(obj)
    return obj, np.asarray(expected)


def test_ribbons():
    for n, triangles, noise in [(5, False, 0), (12, True, .00002), (24, True, .00002)]:
        obj, labels = ribbon(n, triangles, noise)
        surface = Surface(obj, False)
        groups, kinds = surface.segment(.24, 22)
        scores = []
        for label, kind in enumerate([0, 1, 0, -1, 0]):
            target = labels == label
            seed = np.flatnonzero(target)[target.sum() // 2]
            predicted = groups == groups[seed]
            scores.append(round((predicted & target).sum()/(predicted | target).sum(), 3))
            assert kinds[seed] == kind, (label, kinds[seed])
        print("Ribbon", n, "triangle" if triangles else "quad", "IoU", scores)
        assert min(scores) >= .85
        assert len(np.unique(groups)) == 5, len(np.unique(groups))
        # A stop stroke spanning the full ribbon splits the middle panel.
        blocked = np.zeros(len(labels), bool)
        mid = np.flatnonzero(labels == 2)[0] + n*(2 if triangles else 1)*n
        blocked[mid:mid+n*(2 if triangles else 1)] = True
        split, _ = surface.segment(.24, 22, blocked)
        assert split[mid-1] != split[mid+n*(2 if triangles else 1)]
        assert (split[blocked] == -1).all()
        if n == 5:
            obj.scale = (-2,2,2)
            bpy.context.view_layer.update()
            transformed = Surface(obj, False)
            assert np.array_equal(kinds, transformed.segment(.48, 22)[1])
        bpy.data.objects.remove(obj, do_unlink=True)


def test_operator():
    obj = bpy.context.active_object
    mesh = obj.data
    mesh.polygons[0].hide = True
    original = np.full(len(mesh.polygons), 23, np.int32)
    attr = mesh.attributes.new(".sculpt_face_set", "INT", "FACE")
    attr.data.foreach_set("value", original)
    mesh.update()
    bpy.ops.object.mode_set(mode="SCULPT")
    assert bpy.ops.sculpt.panel_sets_all() == {"FINISHED"}
    values = face_sets(mesh)
    assert values[0] == 23 and len(np.unique(values)) == 6, values
    selection = np.array([False,True,False,False,False,False])
    addon.write_groups(obj, selection)
    updated = face_sets(mesh)
    assert updated[1] > values.max() and np.array_equal(updated[~selection], values[~selection])
    assert obj.mode == "SCULPT"
    bpy.ops.object.mode_set(mode="OBJECT")
    # Existing borders across a flat mesh and disconnected coincident pieces.
    obj, _ = ribbon(5, False)
    labels = np.ones(len(obj.data.polygons), np.int32)
    labels[:25] = 2
    attr = obj.data.attributes.new(".sculpt_face_set","INT","FACE")
    attr.data.foreach_set("value", labels)
    surface = Surface(obj, True)
    result, _ = surface.segment(.001,80)
    assert result[0] != result[30]
    assert Surface(obj, False).segment(.001,80)[0][0] == Surface(obj, False).segment(.001,80)[0][30]


def test_dense():
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=501, y_subdivisions=501)
    obj = bpy.context.object
    start = time.perf_counter()
    surface = Surface(obj, False)
    built = time.perf_counter()
    groups, _ = surface.segment(.04,16)
    elapsed = time.perf_counter() - built
    assert np.all(groups == groups[0])
    print(f"{surface.count:,} flat quads: extraction {built-start:.3f}s, segmentation {elapsed:.3f}s")


def test_scoped_edits():
    # Three zones on a continuous grid, with one hidden face inside the cavity.
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=15, y_subdivisions=8)
    obj = bpy.context.object
    mesh = obj.data
    centers = read(mesh.polygons, "center", 3)
    original = np.where(centers[:, 0] < -.25, 10, np.where(centers[:, 0] > .25, 30, 20)).astype(np.int32)
    hidden_face = np.flatnonzero(original == 20)[0]
    mesh.polygons[int(hidden_face)].hide = True
    addon.write_values(obj, original)
    session = addon.FaceEdit(mesh)
    selected = (original == 20) & ~session.hidden
    grown = selected.copy()
    session.resize(grown, True)
    assert grown.sum() > selected.sum() and not grown[hidden_face]
    grown_values = session.edited_values(20, grown)
    assert (grown_values[grown] == 20).all() and np.array_equal(grown_values[~grown], original[~grown])
    shrunk = selected.copy()
    session.resize(shrunk, False)
    released = selected & ~shrunk
    values = session.edited_values(20, shrunk)
    assert released.any() and (values[released] != 20).all()
    assert set(values[released]) == {10, 30}
    assert np.array_equal(values[~released], original[~released])
    # Masked gaps cannot bridge two eligible coplanar regions.
    mask = ~session.hidden & (np.abs(centers[:, 0]) > .35)
    groups = session.normal_groups(mask, .9)
    assert len(np.unique(groups[mask])) == 2
    addon.write_groups(obj, mask, groups)
    after = face_sets(mesh)
    assert len(np.unique(after[mask])) == 2 and np.array_equal(after[~mask], original[~mask])
    print("PASS ring ownership, released neighbors, hidden faces and masked normals boundaries")


def test_beveled_solid():
    bpy.ops.mesh.primitive_cube_add()
    obj = bpy.context.object
    bevel = obj.modifiers.new("Rounded edges", "BEVEL")
    bevel.width = .18
    bevel.segments = 8
    bpy.ops.object.modifier_apply(modifier=bevel.name)
    surface = Surface(obj, False)
    groups, kind = surface.segment(.18, 16)
    counts = {int(k): len(np.unique(groups[kind == k])) for k in np.unique(kind)}
    print("Closed beveled cube group counts", counts)
    assert counts == {0:6, 1:12, 2:8}, counts
    # Remesh separate copies at three densities. Compare against the analytic
    # top panel and upper-right fillet footprint using each face's center.
    for voxel in (.035, .018, .009):
        copy = obj.copy()
        copy.data = obj.data.copy()
        bpy.context.collection.objects.link(copy)
        bpy.context.view_layer.objects.active = copy
        copy.data.remesh_voxel_size = voxel
        bpy.ops.object.voxel_remesh()
        start = time.perf_counter()
        surface = Surface(copy, False)
        groups, kind = surface.segment(.18,16)
        elapsed = time.perf_counter()-start
        pos = read(copy.data.polygons, "center", 3)
        near = np.abs(pos) > .82
        def overlap(mask, point):
            seed = np.argmin(np.square(pos-point).sum(axis=1))
            found = groups == groups[seed]
            return (found & mask).sum()/(found | mask).sum()
        panel = overlap((near.sum(axis=1)==1) & (pos[:,2]>.82), [0,0,1])
        strip = overlap((near.sum(axis=1)==2) & (pos[:,2]>.82) & (pos[:,0]>.82), [.947,0,.947])
        print(f"Voxel {voxel:g}: {len(groups):,} faces, {elapsed:.3f}s, panel IoU {panel:.3f}, bevel IoU {strip:.3f}")
        assert len(np.unique(groups)) == 26 and panel > .89 and strip > .78
        if voxel == .009:
            area = next(a for a in bpy.context.screen.areas if a.type == "VIEW_3D")
            region = next(r for r in area.regions if r.type == "WINDOW")
            reference = []
            with bpy.context.temp_override(area=area, region=region):
                bpy.ops.object.mode_set(mode="SCULPT")
                bpy.ops.ed.undo_push(message="Initialize benchmark undo stack")
                for degrees in (.25,.5,1,2,3,5,8,12,20,60):
                    start = time.perf_counter()
                    assert bpy.ops.sculpt.face_sets_init(mode="NORMALS", threshold=math.cos(math.radians(degrees))) == {"FINISHED"}
                    seconds = time.perf_counter()-start
                    groups = face_sets(copy.data)
                    p = overlap((near.sum(axis=1)==1) & (pos[:,2]>.82), [0,0,1])
                    b = overlap((near.sum(axis=1)==2) & (pos[:,2]>.82) & (pos[:,0]>.82), [.947,0,.947])
                    reference.append((degrees, p, b, seconds))
                bpy.ops.object.mode_set(mode="OBJECT")
            degrees, p, b, seconds = max(reference,key=lambda row: row[1]+row[2])
            print(f"Built-in By Normals, best of ten thresholds by mean overlap: {degrees:g} degrees, panel {p:.3f}, bevel {b:.3f}, operator {seconds:.3f}s")
        bpy.data.objects.remove(copy, do_unlink=True)


def test_sloping_rim():
    vertices = []
    for radius, height in [(1.65, -.6), (1.8, -.43), (1.8, -.13), (1.52, .08), (1.52, None)]:
        for i in range(8):
            theta = i * math.pi / 4
            z = (.36 if i % 2 else .90) if height is None else height
            vertices.append((radius * math.cos(theta), radius * math.sin(theta), z))
    rim = np.array(vertices[-8:])
    apex = len(vertices)
    vertices.append((0, 0, 1.32))
    faces = [tuple(reversed(range(8)))]
    for start in range(0, 32, 8):
        for i in range(8):
            a, b = start+i, start+(i+1)%8
            faces.append((a, b, b+8, a+8))
    faces.extend((32+i, 32+(i+1)%8, apex) for i in range(8))
    for voxel in (.014, .009):
        mesh = bpy.data.meshes.new("Sloping rim")
        mesh.from_pydata(vertices, [], faces)
        mesh.update()
        obj = bpy.data.objects.new("Sloping rim", mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bevel = obj.modifiers.new("Rounded junctions", "BEVEL")
        bevel.width, bevel.segments, bevel.angle_limit = .14, 8, math.radians(8)
        bpy.ops.object.modifier_apply(modifier=bevel.name)
        mesh.remesh_voxel_size = voxel
        bpy.ops.object.voxel_remesh()
        start = time.perf_counter()
        surface = Surface(obj, False)
        groups, kind = surface.segment(.14, 14)
        elapsed = time.perf_counter() - start
        centers = read(obj.data.polygons, "center", 3)
        picked = set()
        for a, b in zip(rim, np.roll(rim, -1, axis=0)):
            axis = b - a
            t = (centers-a) @ axis / (axis @ axis)
            distance = np.linalg.norm(centers-a-t[:, None]*axis, axis=1)
            # Sample the middle 60% of each bevel, excluding both end junctions.
            middle = (t > .2) & (t < .8) & (distance < .14)
            assert np.array_equal(np.unique(kind[middle]), [0, 1])
            feature = groups[middle & (kind == 1)]
            assert len(np.unique(feature)) == 1 and len(feature) > .75 * middle.sum()
            picked.add(int(feature[0]))
        assert len(picked) == 8, "Neighboring rim segments merged across a junction"
        print(f"Sloping rim {voxel}: {surface.count:,} faces, 8 continuous independent bevels, {elapsed:.3f}s")
        bpy.data.objects.remove(obj, do_unlink=True)


def test_normals_cleanup():
    from extension.cleanup import CleanupRegions, surface_areas
    from extension.face_edit import FaceEdit
    nx, ny = 15, 10
    mesh = bpy.data.meshes.new("Cleanup topology")
    vertices = [(x, y, 0) for y in range(ny+1) for x in range(nx+1)]
    corners = [y*(nx+1)+x for y in range(ny) for x in range(nx)]
    mesh.from_pydata(vertices, [], [(i, i+1, i+nx+2, i+nx+1) for i in corners])
    mesh.update()
    obj = bpy.data.objects.new("Cleanup topology", mesh)
    edit = FaceEdit(mesh)
    areas = surface_areas(obj)
    y, x = np.indices((ny, nx)).reshape(2, -1)
    band = (x == 7) | (x == 8)
    labels = np.where(x < 7, 20, 30)
    labels[band] = 100 + y[band]
    islands = (x == 3) & ((y == 3) | (y == 4))
    labels[islands] = 60 + y[islands]
    labels[0] = 80
    scope = np.ones(len(labels), bool)
    index = CleanupRegions(edit, areas, labels, scope)
    for kind in ("MERGE", "CLEAN"):
        assert np.array_equal(index.apply(kind, .5, scope), labels)
    merged = index.apply("MERGE", 5, scope)
    assert len(np.unique(merged[band])) == 1 and np.array_equal(merged[~band], labels[~band])
    painted = band & ((y < 3) | (y > 6))
    local = index.apply("MERGE", 5, painted)
    assert len(np.unique(local[painted])) == 2 and np.array_equal(local[~painted], labels[~painted])
    clean = index.apply("CLEAN", 5, scope)
    assert np.all(clean[islands] == 20) and np.array_equal(clean[~islands], labels[~islands])
    half = islands & (y == 3)
    local = index.apply("CLEAN", 5, half)
    assert np.all(local[half] == 20) and np.array_equal(local[~half], labels[~half])
    # An apparent island touching an excluded face has no provable enclosure.
    scope[(x == 2) & (y == 3)] = False
    assert np.array_equal(CleanupRegions(edit, areas, labels, scope).apply("CLEAN", 5, scope), labels)
    bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.meshes.remove(mesh)
    print("PASS area thresholds, inter-panel strips, enclosed islands, mask gaps and open boundaries")


if __name__ == "__main__":
    addon.register()
    test_ribbons()
    test_operator()
    test_beveled_solid()
    test_sloping_rim()
    test_dense()
    test_scoped_edits()
    test_normals_cleanup()
    addon.unregister()
    print("All geometry and Blender operator checks passed")

"""Exercise result transfer through the registered Blender operators."""
import tempfile
from pathlib import Path

import bpy
import numpy as np


def active(obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


bpy.ops.wm.read_factory_settings(use_empty=True)
import addon_utils
addon_utils.enable("feature_remesh")
bpy.ops.mesh.primitive_grid_add(x_subdivisions=17, y_subdivisions=17, size=2)
source = bpy.context.object
source.name = "Textured skin"
skin = source.vertex_groups.new(name="Skin.L")
other = source.vertex_groups.new(name="Skin.R")
for v in source.data.vertices:
    value = (1 + v.co.x) / 2
    skin.add([v.index], value, "REPLACE")
    other.add([v.index], 1 - value, "REPLACE")

bpy.ops.object.armature_add()
arm = bpy.context.object
arm.data.bones[0].name = "Skin.L"
rig = source.modifiers.new("Skin", "ARMATURE")
rig.object = arm

image = bpy.data.images.new("Color swatch", width=2, height=2)
image.pixels[:] = [1.0, 0.0, 0.0, 1.0] * 4
image.pack()
mats = []
for i in range(2):
    mat = bpy.data.materials.new(f"Skin {i}")
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Roughness"].default_value = .36
    shader.inputs["Metallic"].default_value = .65
    shader.inputs["Alpha"].default_value = .8
    shader.inputs["Base Color"].default_value = (0, 1, 0, 1)
    if not i:
        tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
        tex.image = image
        mat.node_tree.links.new(tex.outputs[0], shader.inputs["Base Color"])
    source.data.materials.append(mat)
    mats.append(mat)
for face in source.data.polygons:
    face.material_index = int(face.center.x > 0)
active(source)
bpy.context.scene.feature_remesh_target = 100
bpy.context.scene.feature_remesh_settings.hide_input = False
assert bpy.ops.object.feature_remesh() == {"FINISHED"}
target = bpy.context.active_object
assert target != source and target.feature_remesh_owner == source
assert list(target.vertex_groups.keys()) == ["Skin.L", "Skin.R"]
def check_gradient(obj):
    for v in obj.data.vertices:
        weights = {obj.vertex_groups[g.group].name: g.weight for g in v.groups}
        assert abs(weights.get("Skin.L", 0) - (1 + v.co.x) / 2) < 1e-4
        assert abs(weights.get("Skin.R", 0) - (1 - v.co.x) / 2) < 1e-4

check_gradient(target)
arm.pose.bones[0].location.x = .3
bpy.context.view_layer.update()
posed = target.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
weighted_vertex = max(target.data.vertices, key=lambda v: v.co.x)
assert abs(posed.vertices[weighted_vertex.index].co.x - weighted_vertex.co.x - .3) < .0001
arm.pose.bones[0].location.x = 0

target.location.x = 3
extra = target.vertex_groups.new(name="Result mask")
extra.add([0], .4, "REPLACE")
target.vertex_groups["Skin.L"].remove([0])
assert bpy.ops.object.feature_transfer_weights() == {"FINISHED"}
assert abs(target.vertex_groups["Result mask"].weight(0) - .4) < 1e-5
check_gradient(target)
assert bpy.ops.object.feature_reapply_textures() == {"FINISHED"}
assert list(target.data.materials) == mats
assert {f.material_index for f in target.data.polygons} == {0, 1}
uv = target.data.uv_layers.active
for loop in target.data.loops:
    xy = target.data.vertices[loop.vertex_index].co.xy
    assert np.allclose(uv.uv[loop.index].vector, (np.array(xy) + 1) / 2, atol=1e-4)

assert bpy.ops.object.feature_bake_textures(resolution="256") == {"FINISHED"}
assert len(target.data.uv_layers) == 2 and target.data.uv_layers.active.name.startswith("B-remesh Bake")
assert len(target.data.materials) == 1
baked = target.active_material
nodes = {n.label: n.image for n in baked.node_tree.nodes if n.type == "TEX_IMAGE"}
assert len(nodes) == 5 and all(im.packed_file for im in nodes.values())
# Inspect pixels at face centers, away from padding and the source material seam.
def sample(channel, face):
    center = np.mean([target.data.uv_layers.active.uv[i].vector[:] for i in face.loop_indices], axis=0)
    x, y = np.clip(np.floor(center * 256).astype(int), 0, 255)
    offset = 4 * (256 * int(y) + int(x))
    return nodes[channel].pixels[offset:offset + 3]

for sign, color in [(-1, [1, 0, 0]), (1, [0, 1, 0])]:
    face = min(target.data.polygons, key=lambda f: (f.center.x - sign * .5)**2 + f.center.y**2)
    assert np.allclose(sample("Base Color", face), color, atol=.05), sample("Base Color", face)
    for ch, val in [("Roughness", .36), ("Metallic", .65), ("Alpha", .8), ("Normal", [.5, .5, 1])]:
        assert np.allclose(sample(ch, face), val, atol=.02), (ch, sample(ch, face))
check_gradient(target)
assert list(source.data.materials) == mats and len(source.data.uv_layers) == 1
with tempfile.TemporaryDirectory() as temp:
    path = str(Path(temp) / "transfer.blend")
    target_name = target.name
    bpy.ops.wm.save_as_mainfile(filepath=path)
    bpy.ops.wm.open_mainfile(filepath=path)
    target = bpy.data.objects[target_name]
    assert all(n.image.packed_file for n in target.active_material.node_tree.nodes if n.type == "TEX_IMAGE")
    active(target)
    assert bpy.ops.object.feature_reapply_textures() == {"FINISHED"}
    assert target.data.uv_layers.active.name == "UVMap"
    # Exercise the same process boundary the sidebar uses in interactive Blender.
    from types import SimpleNamespace
    from feature_remesh import FeatureRemeshSettings, executable
    from feature_remesh.remesh_worker import RemeshJob
    source = target.feature_remesh_owner
    settings = bpy.context.scene.feature_remesh_settings
    options = SimpleNamespace(**{k: getattr(settings, k) for k in FeatureRemeshSettings.__annotations__})
    job = RemeshJob(Path(temp))
    try:
        job.start(SimpleNamespace(surface=source.data, source=source, target=100,
                                  job_settings=options, mirror_direction=0), executable(bpy.context))
        job.process.wait(timeout=90)
        result, _ = job.result(source.data)
        probe = bpy.data.objects.new("Worker result", result)
        assert list(probe.vertex_groups.keys()) == ["Skin.L", "Skin.R"]
        check_gradient(probe)
        assert list(result.materials) == list(source.data.materials)
        assert {p.material_index for p in result.polygons} == {0, 1}
    finally:
        job.close()
    active(source)
    settings.hide_input = True
    override = bpy.data.materials.new("Object-linked appearance")
    source.material_slots[0].link = "OBJECT"
    source.material_slots[0].material = override
    original = source.data
    assert bpy.ops.object.feature_remesh() == {"FINISHED"}
    assert source.feature_remesh_transfer_surface == original
    assert bpy.ops.object.feature_reapply_textures() == {"FINISHED"}
    assert source.material_slots[0].material == override
    assert bpy.ops.object.feature_transfer_weights() == {"FINISHED"}
    assert bpy.context.active_object == source
print("PASS: remesh, armature pose, named weights, original UVs and materials, five packed bake maps and reload")

# A remeshed quad straddles two distant UV islands. Its center lies on the
# left patch. Moving the source a little above it also tests the bake cage
# on a small, non-uniformly scaled imported object.
from feature_remesh.bridge import commit_mesh
bpy.ops.wm.read_factory_settings(use_empty=True)
addon_utils.enable("feature_remesh")
def patch(name, xs, height):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(x, y, height) for x in xs for y in (0, 1)], [],
                     [(2*i, 2*i+2, 2*i+3, 2*i+1) for i in range(len(xs)-1)])
    mesh.update()
    return mesh

original = patch("Painted patches", [0, .7, 1], .02)
uv = original.uv_layers.new(name="Paint")
for f in original.polygons:
    for j in f.loop_indices:
        co = original.vertices[original.loops[j].vertex_index].co
        uv.uv[j].vector = (co.x + 4 * f.index, co.y)
paint = bpy.data.materials.new("Black paint")
paint.use_nodes = True
paint.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (0, 0, 0, 1)
original.materials.append(paint)
target = bpy.data.objects.new("Repeated remesh", original)
bpy.context.scene.collection.objects.link(target)
target.scale = (.0002, .0003, .0001)
active(target)
for i in range(2):
    commit_mesh(bpy.context, target, patch("Coarse", [0, 1], 0), True)
assert target.feature_remesh_appearance_surface == original
assert target.feature_remesh_transfer_surface != original
assert bpy.ops.object.feature_reapply_textures() == {"FINISHED"}
for loop in target.data.loops:
    co = target.data.vertices[loop.vertex_index].co
    assert np.allclose(target.data.uv_layers["Paint"].uv[loop.index].vector, co.xy, atol=1e-5)
assert bpy.ops.object.feature_bake_textures(resolution="256", distance=.00001) == {"FINISHED"}
maps = {n.label: n.image for n in target.active_material.node_tree.nodes if n.type == "TEX_IMAGE"}
assert maps["Base Color"].pixels[4*(128*256+128):4*(128*256+128)+4] == (0, 0, 0, 1)
assert maps["Alpha"].pixels[4*(128*256+128)] > .99
saved_mesh = target.data
other = bpy.data.objects.new("Distant source", original)
bpy.context.scene.collection.objects.link(other)
other.location.x = 100
other.select_set(True)
bpy.context.view_layer.update()
image_count = len(bpy.data.images)
try:
    bpy.ops.object.feature_bake_textures(resolution="256", distance=.00001)
except RuntimeError as exc:
    assert "missed the source" in str(exc)
else:
    raise AssertionError("An entirely missed bake should report an error")
assert target.data == saved_mesh and len(bpy.data.images) == image_count
print("PASS: retained original across two replacements, consistent UV island, scaled bake of black paint")

"""Run with Blender --background --addons feature_remesh --python blender/verify_hotspots.py."""
import sys
from time import perf_counter

import bmesh
import bpy
import numpy as np

from feature_remesh.diagnostics import hotspots
from feature_remesh.guided import values
from feature_remesh.surface import indexed_mesh

scene = bpy.context.scene
settings = scene.feature_remesh_settings
settings.materials = False
size = 991 if "--dense" in sys.argv else 65
grid = np.arange(size * size, dtype=np.int32).reshape(size, size)
y, x = np.indices(grid.shape)
# Tight sampling at the left, wide regular faces at the right.
coords = np.column_stack((np.where(x < size // 2, .2 * x, x - .8 * (size // 2)).ravel(),
                          y.ravel(), np.zeros(grid.size)))
a, b, c, d = grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]
tris = np.stack((a, b, c, a, c, d), axis=-1).reshape(-1, 3)
mesh = indexed_mesh("Crowded panel", coords, tris)
obj = bpy.data.objects.new("Crowded panel", mesh)
scene.collection.objects.link(obj)
bpy.ops.object.select_all(action="DESELECT")
obj.select_set(True)
bpy.context.view_layer.objects.active = obj
# Fragmented paint occupies only the top-left quarter. A long seam runs
# through the open lower-right panel, and the lower-left is dense but unmarked.
rows, cols = np.indices((size - 1, size - 1))
island = (rows > size * .55) & (cols < size * .45)
sets = np.repeat(np.where(island, 2 + (rows + cols) % 2, 1).ravel(), 2).astype(np.int32)
layer = mesh.attributes.new(".sculpt_face_set", "INT", "FACE")
layer.data.foreach_set("value", sets)
edges = values(mesh.edges, "vertices", np.int32, 2)
seams = ((edges // size == size // 4).all(axis=1) & (edges % size > size * .6).all(axis=1))
mesh.edges.foreach_set("use_seam", seams)
visible = mesh.attributes.new(".hide_poly", "BOOLEAN", "FACE")
hidden = sets == 3
visible.data.foreach_set("value", hidden)
start = perf_counter()
expected, reasons = hotspots(mesh, settings, "CONSTRAINTS", 10)
assert expected.any() and not np.any(hidden & expected)
assert reasons["face-set border"] > 0 and reasons["seam"] == 0, reasons
explicit, reasons = hotspots(mesh, settings, "CONSTRAINTS", 100, "MARKS")
assert explicit.any() and reasons["seam"] == np.count_nonzero(seams)
assert not np.any(expected & explicit)
dense, _ = hotspots(mesh, settings, "DENSITY", 10)
assert np.any(dense & (sets == 1) & ~expected) and not np.any(dense & hidden)
# The entry point must work directly from Sculpt Mode, and on a repeat run in Edit Mode.
bpy.ops.object.mode_set(mode="SCULPT")
assert bpy.ops.mesh.feature_select_hotspots(metric="CONSTRAINTS") == {"FINISHED"}
assert obj.mode == "EDIT" and tuple(scene.tool_settings.mesh_select_mode) == (False, False, True)
def verify_selected(mask):
    bm = bmesh.from_edit_mesh(mesh)
    picked = np.fromiter((face.select for face in bm.faces), bool, count=len(mesh.polygons))
    assert np.array_equal(picked, mask), (int(picked.sum()), int(mask.sum()))
verify_selected(expected)
assert bpy.ops.mesh.feature_select_hotspots(metric="CONSTRAINTS", scope="MARKS", percent=100) == {"FINISHED"}
verify_selected(explicit)
bpy.ops.object.mode_set(mode="OBJECT")
assert np.array_equal(values(mesh.attributes[".sculpt_face_set"].data, "value", np.int32), sets)
assert np.array_equal(values(mesh.edges, "use_seam", np.bool_), seams)
assert np.array_equal(values(mesh.polygons, "hide", np.bool_), hidden)
print(f"Passed on {len(sets):,} faces in {perf_counter() - start:.2f}s", flush=True)

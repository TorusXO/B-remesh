"""Select source faces where protected edges or input triangles crowd the surface."""

import bpy
import numpy as np
from bpy.props import EnumProperty, IntProperty

from .bridge import GUIDE
from .guided import values
from .surface import region_border_mask, source_edge_marks


def constraint_channels(mesh, settings, scope):
    channels = {}
    if scope != "FACE_SETS":
        _, explicit, _ = source_edge_marks(mesh, settings.normals)
        for key, name in (("use_seam", "seam"), ("use_edge_sharp", "sharp"),
                          ("crease_edge", "crease"), ("bevel_weight_edge", "bevel"), (GUIDE, "guide")):
            data = explicit[key]
            if data is not None and np.any(data):
                channels[name] = data if data.dtype == np.bool_ else (data > 0 if key == "crease_edge" else data != 0)
    if scope != "MARKS":
        for attr, name in ((".sculpt_face_set", "face-set border"), ("material_index", "material border")):
            if attr == "material_index" and (scope == "FACE_SETS" or not settings.materials):
                continue
            mask = region_border_mask(mesh, attr)
            if mask is not None and mask.any():
                channels[name] = mask
    return channels


def hotspots(mesh, settings, metric, percent, scope="ALL"):
    counts = values(mesh.polygons, "loop_total", np.int32)
    if not len(counts):
        raise ValueError("The mesh has no faces")
    starts = values(mesh.polygons, "loop_start", np.int32)
    vertices = values(mesh.loops, "vertex_index", np.int32)
    area = values(mesh.polygons, "area", np.float32)
    if not np.isfinite(area).all() or area.max() <= 0:
        raise ValueError("The mesh has no measurable surface area")
    eligible = ~values(mesh.polygons, "hide", np.bool_)
    if not eligible.any():
        raise ValueError("Reveal some faces before inspecting density")

    def distribute(mass):
        # Give every corner its share of the face, then collect the shares
        # on its vertex. Close parallel sheets keep independent scores.
        return np.bincount(vertices, weights=np.repeat(mass / counts, counts),
                           minlength=len(mesh.vertices))

    area_at_vertex = distribute(area)
    channels = {}
    if metric == "CONSTRAINTS":
        channels = constraint_channels(mesh, settings, scope)
        if not channels:
            raise ValueError("No matching marked edges or region borders on this mesh")
        marked = np.zeros(len(mesh.edges), np.bool_)
        for mask in channels.values():
            marked |= mask
        corner_edges = values(mesh.loops, "edge_index", np.int32)
        eligible &= np.logical_or.reduceat(marked[corner_edges], starts)
        if not eligible.any():
            raise ValueError("No visible faces touch the matching edges")
        edges = values(mesh.edges, "vertices", np.int32, 2)
        mass_at_vertex = .5 * np.bincount(edges[marked].ravel(), minlength=len(mesh.vertices))
    else:
        mass_at_vertex = distribute(counts - 2)

    # One-ring support measures local concentration and damps single slivers.
    support = np.add.reduceat(area_at_vertex[vertices], starts)
    mass = np.add.reduceat(mass_at_vertex[vertices], starts)
    scores = mass / np.maximum(support, np.finfo(np.float32).tiny)
    candidates = scores[eligible]
    low, high = candidates.min(), candidates.max()
    uniform = np.isclose(low, high, rtol=1e-5, atol=0)
    if uniform and metric == "DENSITY" and percent < 100:
        raise ValueError("Visible faces have uniform local triangle density")
    cutoff = np.percentile(candidates, 100 - percent)
    selected = eligible & (scores >= cutoff * (1 - 1e-5))
    if percent < 100 and not uniform and np.isclose(cutoff, low, rtol=1e-5, atol=0):
        selected &= scores > low * (1 + 1e-5)
    reasons = {}
    if channels:
        selected_edges = np.zeros(len(mesh.edges), np.bool_)
        selected_edges[corner_edges[np.repeat(selected, counts)]] = True
        reasons = {name: np.count_nonzero(mask & selected_edges) for name, mask in channels.items()}
    return selected, reasons


class FEATURE_OT_select_hotspots(bpy.types.Operator):
    bl_idname = "mesh.feature_select_hotspots"
    bl_label = "Select Remesh Hotspots"
    bl_description = "Enter face-select Edit Mode and select the most crowded visible areas of the active mesh"
    bl_options = {"REGISTER", "UNDO"}

    metric: EnumProperty(name="Measure", items=(
        ("CONSTRAINTS", "Crowded Constraints", "Marked edge segments per unit of nearby surface area"),
        ("DENSITY", "Dense Geometry", "Input triangles per unit of nearby surface area")))
    scope: EnumProperty(name="Edge Sources", items=(
        ("ALL", "Marks and Borders", "Include explicit marks, face sets and enabled material borders"),
        ("MARKS", "Explicit Marks Only", "Seams, sharp or split normals, creases, bevel weights and marked guides"),
        ("FACE_SETS", "Face Set Borders Only", "Only edges between different sculpt face sets")))
    percent: IntProperty(name="Densest Fraction", subtype="PERCENTAGE", min=1, max=100, default=10,
                         description="Percent of eligible visible faces to select, including ties at the cutoff")

    @classmethod
    def poll(cls, context):
        from . import _running_job
        obj = context.active_object
        return (_running_job is None and obj is not None and obj.type == "MESH"
                and obj.mode in {"SCULPT", "EDIT", "OBJECT"} and obj.is_editable and obj.data.is_editable)

    def draw(self, context):
        self.layout.prop(self, "metric")
        if self.metric == "CONSTRAINTS":
            self.layout.prop(self, "scope")
        self.layout.prop(self, "percent")

    def execute(self, context):
        obj = context.active_object
        if obj.mode == "EDIT":
            obj.update_from_editmode()
        try:
            selected, reasons = hotspots(obj.data, context.scene.feature_remesh_settings,
                                         self.metric, self.percent, self.scope)
        except ValueError as exc:
            self.report({"INFO"}, str(exc))
            return {"CANCELLED"}

        # Enter Edit Mode only after finding a selection. Flush hidden and
        # visible element selection consistently through Blender's edit mesh.
        if obj.mode != "EDIT":
            if obj.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
            with context.temp_override(selected_objects=[obj], selected_editable_objects=[obj]):
                bpy.ops.object.mode_set(mode="EDIT")
        import bmesh
        context.tool_settings.mesh_select_mode = (False, False, True)
        bm = bmesh.from_edit_mesh(obj.data)
        bm.select_mode = {"FACE"}
        for face in bm.faces:
            face.select_set(False)
        for edge in bm.edges:
            edge.select = False
        for vertex in bm.verts:
            vertex.select = False
        bm.select_history.clear()
        bm.faces.ensure_lookup_table()
        for i in np.flatnonzero(selected):
            bm.faces[int(i)].select_set(True)
        bm.select_flush_mode()
        bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        summary = ", ".join(f"{count:,} {name}" for name, count in reasons.items() if count)
        message = f"Selected {selected.sum():,} faces"
        self.report({"INFO"}, f"{message} ({summary})" if summary else message)
        return {"FINISHED"}

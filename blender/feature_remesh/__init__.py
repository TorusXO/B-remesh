bl_info = {
    "name": "B-remesh",
    "author": "B-remesh",
    "version": (0, 26, 0),
    "blender": (4, 2, 0),
    "location": "3D View > Sidebar > B-remesh",
    "category": "Mesh",
}

import hashlib
import numpy as np
import os
import re
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import bmesh
import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from .bridge import GUIDE, commit_mesh, result_mesh_from_obj, serialize
from . import diagnostics, guided, mirror_picker, progress, seam_repair, transfer
from .remesh_worker import RemeshJob

_running_job = None
from .caps import align_caps
from .charts import UnsupportedChart, build_cage, region_labels, sample_surface
from .regions import fit_regions
from .surface import remesh_surface, route_small_contour, triangle_count
from .patch_layout import (
    rebuild_painted_mesh,
    relax_surface,
    space_interior,
    join_uv_samples,
    repair_folded_quads,
)


def mesh_signature(mesh, has_groups=False):
    """Fingerprint the inputs used to retopologize or transfer surface data."""
    digest = hashlib.blake2b(digest_size=20)

    def values(collection, name, width, dtype):
        buffer = np.empty(len(collection) * width, dtype=dtype)
        collection.foreach_get(name, buffer)
        digest.update(buffer)

    values(mesh.vertices, "co", 3, np.float32)
    values(mesh.edges, "vertices", 2, np.int32)
    values(mesh.loops, "vertex_index", 1, np.int32)
    values(mesh.polygons, "loop_total", 1, np.int32)
    values(mesh.polygons, "material_index", 1, np.int32)
    values(mesh.polygons, "use_smooth", 1, np.bool_)
    for name in ("use_seam", "use_edge_sharp"):
        values(mesh.edges, name, 1, np.bool_)
    for name in ("crease_edge", "bevel_weight_edge", GUIDE, guided.FLOW_GUIDE, ".sculpt_face_set", ".sculpt_mask", ".sps_border_mode"):
        attr = mesh.attributes.get(name)
        if attr is not None:
            if name == "bevel_weight_edge" and not np.any(guided.values(attr.data,"value",np.float32)):
                continue
            digest.update(name.encode())
            dtype = {"INT": np.int32, "BOOLEAN": np.bool_, "FLOAT": np.float32}[
                attr.data_type
            ]
            values(attr.data, "value", 1, dtype)
    for uv in mesh.uv_layers:
        digest.update(uv.name.encode())
        values(uv.uv, "vector", 2, np.float32)
    for attr in mesh.color_attributes:
        digest.update((attr.name + attr.domain).encode())
        values(attr.data, "color", 4, np.float32)
    if mesh.color_attributes.active_color:
        digest.update(mesh.color_attributes.active_color.name.encode())
    if mesh.has_custom_normals:
        values(mesh.corner_normals, "vector", 3, np.float32)
    if has_groups:
        for i, v in enumerate(mesh.vertices):
            if v.groups:
                digest.update(repr((i, [(g.group, g.weight) for g in v.groups])).encode())
    digest.update(
        repr([mat.name_full if mat else None for mat in mesh.materials]).encode()
    )
    return digest.hexdigest()


def executable(context):
    prefs = context.preferences.addons.get(__package__)
    configured = prefs.preferences.engine_path if prefs else ""
    config = Path(__file__).with_name("engine_path.txt")
    installed_engine = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "B-remesh" / "B-remesh.exe"
    development_engine = Path(__file__).resolve().parents[2] / "build" / "B-remesh.exe"
    path = (
        configured
        or os.getenv("FEATURE_REMESH_ENGINE")
        or (
            config.read_text(encoding="utf-8").strip()
            if config.exists()
            else installed_engine if installed_engine.is_file() else development_engine
        )
    )
    path = Path(bpy.path.abspath(str(path)))
    if not path.is_file():
        raise ValueError("Install the Windows engine or set the B-remesh.exe path in add-on preferences.")
    return str(path)


class FeatureRemeshPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__
    engine_path: StringProperty(name="B-remesh.exe", subtype="FILE_PATH")

    def draw(self, context):
        self.layout.prop(self, "engine_path")


class FeatureRemeshSettings(bpy.types.PropertyGroup):
    adaptive: FloatProperty(
        name="Adaptive Size",
        subtype="PERCENTAGE",
        min=0,
        max=100,
        default=100,
        description=(
            "Curvature-aware remeshing aims for evenly sized quads at 0%. At 100% it concentrates small quads "
            "on tight bends and allows larger quads on flats. In grid refinement, 0% gives strips "
            "equal weight and 100% weights them by edge length. Contour cages and fixed marked rows "
            "use their own spacing. Quad Count sets the requested total"
        ),
    )
    adapt_count: BoolProperty(
        name="Adapt Quad Count",
        default=True,
        description="Allow the nearest conforming grid if the requested refinement count cannot be reached",
    )
    vertex_color: BoolProperty(
        name="Use Vertex Color",
        description="Use the active color attribute to bias grid density along edge loops; red increases density, cyan decreases it, and white is neutral",
    )
    plan_rows: BoolProperty(
        name="Plan Quad Rows", default=True,
        description="Build shared rows on a coarse patch grid for dense or soft-guided surfaces with adaptive count",
    )
    follow_contours: BoolProperty(
        name="Follow Shape Contours", default=True,
        description="Find sculpt contours automatically and guide quad rows across adjacent panels",
    )
    guide_strength: FloatProperty(
        name="Flow Guide Strength", min=0, max=1, default=0.85,
        description="Weight of artist-marked tangents in the quad orientation solve",
    )
    paint_density: FloatProperty(
        name="Quads density (paint)",
        min=0.25,
        max=4,
        default=1,
        description="Strength of the active color attribute's density influence during refinement",
    )
    materials: BoolProperty(
        name="Use Materials",
        default=True,
        description="Use material boundaries to guide quad edges and nearby rows",
    )
    face_set_loops: BoolProperty(
        name="Face Set Loops",
        description="Build surrounding quad rows on both sides of enclosed sculpt face sets",
        default=False,
    )
    fast_panel_cage: BoolProperty(
        name="Fast Panel Cage",
        description="Fit shared curves on dense face sets and reduce applied borders in two stages. "
                    "The quad layout can change. Fit and transfer still use the original surface",
        default=False,
    )
    normals: BoolProperty(
        name="Use Normals Splitting",
        default=False,
        description="Protect split corner normals when pairing triangles",
    )
    hard_edges: BoolProperty(
        name="Detect Hard Edges by angle",
        default=True,
        description="Mark input edges with a face angle above 45 degrees as flow constraints",
    )
    cap_frame: EnumProperty(
        name="Cap Grid",
        items=(
            (
                "LOCAL",
                "Object Axes",
                "Align the center of round painted caps to the nearest object coordinate plane",
            ),
            (
                "WORLD",
                "World Axes",
                "Align the center of round painted caps to the nearest world coordinate plane",
            ),
            ("BORDER", "Border Only", "Orient the cap from its border shape"),
        ),
        default="LOCAL",
    )
    symmetry_x: BoolProperty(
        name="X", description="Use matching grid counts across X-mirrored source edges"
    )
    symmetry_y: BoolProperty(
        name="Y", description="Use matching grid counts across Y-mirrored source edges"
    )
    symmetry_z: BoolProperty(
        name="Z", description="Use matching grid counts across Z-mirrored source edges"
    )
    mirror_one_side: BoolProperty(
        name="Mirror One Side",
        default=False,
        description=(
            "For a single-axis contour or marked cage, fit the positive half and reflect its shape "
            "across the object origin. This replaces opposite-side detail, including unmatched islands and holes. "
            "A marked cage copies the marks from the half with more marked edges. Turn off to fit both source sides"
        ),
    )
    mirror: BoolProperty(
        name="Mirror",
        description="Choose the source side in the viewport when you click Remesh",
        get=lambda self: self.get("mirror", self.mirror_one_side or self.symmetry_x
                                  or self.symmetry_y or self.symmetry_z),
        set=lambda self, value: self.__setitem__("mirror", value),
    )
    hide_input: BoolProperty(
        name="Replace Input Mesh",
        default=True,
        description="Update the selected object in place. Turn off to keep one separate output object",
    )


class FEATURE_OT_reset(bpy.types.Operator):
    bl_idname = "scene.feature_remesh_reset"
    bl_label = "Reset Settings"
    bl_options = {"UNDO"}

    def execute(self, context):
        scene = context.scene
        scene.property_unset("feature_remesh_target")
        for name in FeatureRemeshSettings.__annotations__:
            scene.feature_remesh_settings.property_unset(name)
        return {"FINISHED"}


class FEATURE_OT_face_sets(bpy.types.Operator):
    bl_idname = "object.feature_face_sets_to_materials"
    bl_label = "Face Sets 2 Materials"
    bl_description = "Assign a material slot to each sculpt face set on the active mesh"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return (
            obj
            and obj.type == "MESH"
            and obj.mode == "OBJECT"
            and ".sculpt_face_set" in obj.data.attributes
        )

    def execute(self, context):
        mesh = context.active_object.data
        values = [entry.value for entry in mesh.attributes[".sculpt_face_set"].data]
        slots = {}
        for value in sorted(set(values)):
            name = f"Face Set {value}"
            slot = mesh.materials.find(name)
            if slot < 0:
                mesh.materials.append(
                    bpy.data.materials.get(name) or bpy.data.materials.new(name)
                )
                slot = len(mesh.materials) - 1
            slots[value] = slot
        for face, value in zip(mesh.polygons, values):
            face.material_index = slots[value]
        return {"FINISHED"}


def previous_results(context):
    active = context.active_object
    suffix = " • Remesh"
    if not active or suffix not in active.name:
        return []
    stem = active.name.split(suffix)[0]
    pattern = re.compile(
        re.escape(stem) + "(?:" + re.escape(suffix) + r")+(?:\.\d{3})?"
    )
    return [
        o
        for o in context.scene.objects
        if o != active
        and o.type == "MESH"
        and o.hide_render
        and o.hide_get()
        and o.is_editable
        and o.users_scene[:] == (context.scene,)
        and pattern.fullmatch(o.name)
    ]


class FEATURE_OT_archive(bpy.types.Operator):
    bl_idname = "object.feature_archive_previous"
    bl_label = "Archive Previous Results"
    bl_description = "Review hidden outputs from the earlier add-on and move them to a recoverable collection outside the scene"
    bl_options = {"UNDO"}

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(
            self, width=420, confirm_text="Archive listed objects"
        )

    def draw(self, context):
        for obj in previous_results(context):
            self.layout.label(text=obj.name, icon="OUTLINER_OB_MESH")
        self.layout.label(text="These objects remain in the file under Collections.")

    def execute(self, context):
        items = previous_results(context)
        if not items:
            return {"CANCELLED"}
        archive = bpy.data.collections.new("B-remesh Archive")
        archive.use_fake_user = True
        for obj in items:
            collections = list(obj.users_collection)
            archive.objects.link(obj)
            for collection in collections:
                collection.objects.unlink(obj)
        self.report(
            {"INFO"}, f"Archived {len(items)} previous outputs in {archive.name}"
        )
        return {"FINISHED"}


class FEATURE_OT_mark(bpy.types.Operator):
    bl_idname = "mesh.feature_remesh_mark"
    bl_label = "Mark selected edges"
    bl_options = {"REGISTER", "UNDO"}
    kind: EnumProperty(items=[("CREASE", "Crease", ""), ("GUIDE", "Guide", ""), ("FLOW", "Flow guide", "")])
    clear: BoolProperty(default=False)

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" and context.edit_object is not None

    def execute(self, context):
        mesh = context.edit_object.data
        bm = bmesh.from_edit_mesh(mesh)
        if not any(edge.select for edge in bm.edges):
            self.report({"WARNING"}, "Select at least one edge")
            return {"CANCELLED"}
        # Both Blender's crease attribute and the persistent guide mask are numeric edge layers.
        layers, name = (
            (bm.edges.layers.float, "crease_edge")
            if self.kind == "CREASE"
            else (bm.edges.layers.bool, guided.FLOW_GUIDE if self.kind == "FLOW" else GUIDE)
        )
        layer = layers.get(name)
        if layer is None:
            layer = layers.new(name)
        for edge in bm.edges:
            if edge.select:
                edge[layer] = 0 if self.clear else 1
        bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
        return {"FINISHED"}


def check_output_count(input_count, target, count, adaptive):
    tolerance = max(1, round(0.01 * target)) if adaptive else 0
    if abs(count - target) <= tolerance:
        return
    if count > max(target + 4, 1.25 * target):
        raise ValueError(
            f"Requested {target:,} quads and the layout produced {count:,}. The input mesh was kept."
        )
    if target < input_count <= count and input_count > 2:
        raise ValueError(
            f"Protected topology kept {count:,} faces at a target of {target:,}."
        )


class FEATURE_OT_run(bpy.types.Operator):
    bl_idname = "object.feature_remesh"
    bl_label = "Remesh selected mesh"
    bl_options = {"REGISTER", "UNDO"}
    editor: BoolProperty(name="Open Qt editor", default=False, options={"HIDDEN"})
    mirror_direction: IntProperty(
        name="Mirror source direction", min=-3, max=3, default=0,
        description="Signed local axis of the source half (1=X, 2=Y, 3=Z)",
        options={"HIDDEN", "SKIP_SAVE"},
    )

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return (
            _running_job is None
            and mirror_picker.active is None
            and context.mode in {"OBJECT", "SCULPT"}
            and obj
            and obj.type == "MESH"
            and obj.select_get()
        )

    def redraw(self, context):
        for window in context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()

    def cleanup(self, context):
        global _running_job
        if getattr(self, "_picker", None) is not None:
            if mirror_picker.active is self._picker:
                mirror_picker.close()
            self._picker = None
        if getattr(self, "worker", None) is not None:
            self.worker.close()
            self.worker = None
            _running_job = None
            self.redraw(context)
        if getattr(self, "timer", None):
            context.window_manager.event_timer_remove(self.timer)
            self.timer = None
        if getattr(self, "process", None) and self.process.poll() is None:
            if self.editor and getattr(self, "field_job", False):
                Path(str(self.output) + ".cancel").touch()
                try:
                    self.process.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    pass
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait()
        if getattr(self, "errors", None):
            self.errors.close()
        if getattr(self, "directory", None):
            self.directory.cleanup()
        cage = getattr(self, "cage", None)
        if cage is not None and cage.users == 0:
            bpy.data.meshes.remove(cage)
        self.cage = None
        if (
            getattr(self, "restore_sculpt", False)
            and context.object in (self.source, getattr(self, "result", None))
            and context.mode == "OBJECT"
        ):
            bpy.ops.object.mode_set(mode="SCULPT")
        self.restore_sculpt = False

    def cancel(self, context):
        self.cleanup(context)

    def finish(self, context):
        if self.process.returncode:
            self.errors.flush()
            message = self.log.read_text(encoding="utf-8", errors="replace").strip()
            raise ValueError(message or "B-remesh exited with an error")
        if not self.output.is_file():
            self.report({"INFO"}, "Qt editor closed without sending a result")
            return {"CANCELLED"}
        if (
            context.active_object != self.source
            or self.source.mode != "OBJECT"
            or (
                self.job_settings.cap_frame == "WORLD"
                and progress.world_basis is None
                and not np.array_equal(
                    self.job_settings.cap_matrix,
                    np.array(self.source.matrix_world.to_3x3()),
                )
            )
            or serialize(self.source.data, self.job_settings)[0] != self.snapshot
        ):
            raise ValueError(
                "The source mesh changed during this job. Run again on the updated mesh."
            )
        if self.field_job:
            with bpy.data.libraries.load(str(self.output), link=False) as (
                available,
                loaded,
            ):
                loaded.meshes = available.meshes
            mesh = loaded.meshes[0]
            for material in self.source.data.materials:
                mesh.materials.append(material)
        else:
            mesh = result_mesh_from_obj(
                self.cage if self.cage is not None else self.source.data,
                self.output,
                self.creases,
                self.guides,
            )
        return self.finish_mesh(context, mesh)

    def finish_mesh(self, context, mesh, *, retain_surface=False):
        if self.cage is not None:
            try:
                has_grid = mesh.attributes.get(".b_remesh_constraint") is not None
                fallback_adaptive = (
                    self.job_settings.adaptive
                    if self.region_job and not has_grid
                    else 0
                )
                if self.region_job and (mesh != self.cage or fallback_adaptive > 0):
                    fit_regions(
                        self.surface,
                        mesh,
                        self.job_settings,
                        executable(context),
                        fair_guides=False,
                        adaptive=fallback_adaptive,
                    )
                if self.region_job and has_grid:
                    progress.report(0.39, "Relaxing surface corners")
                    relax_surface(mesh, self.surface)
                    progress.report(0.46, "Fitting quad spacing")
                    space_interior(
                        mesh,
                        self.surface,
                        ".b_remesh_constraint",
                        self.job_settings.adaptive,
                    )
                    progress.report(0.84, "Repairing quad corners")
                    repair_folded_quads(mesh)
                    relax_surface(mesh, self.surface)
                    repair_folded_quads(mesh)
                    align_caps(mesh, self.surface, self.job_settings.cap_matrix)
                    relax_surface(mesh, self.surface, repair_only=True)
                progress.report(0.94, "Transferring surface attributes")
                sample_surface(self.surface, mesh)
                lock = mesh.attributes.get(".b_remesh_constraint")
                if lock is not None:
                    join_uv_samples(mesh)
                    mesh.attributes.remove(lock)
            except Exception:
                if mesh != self.cage and mesh.users == 0:
                    bpy.data.meshes.remove(mesh)
                raise
        count = len(mesh.polygons)
        if not self.editor:
            try:
                check_output_count(
                    self.input_count, self.target, count, self.job_settings.adapt_count
                )
            except ValueError:
                if mesh.users == 0 and mesh != self.cage:
                    bpy.data.meshes.remove(mesh)
                raise
        retain_surface = retain_surface or self.region_job
        if self.loop_fallback and mesh != self.surface:
            mesh["b_remesh_loop_result"] = "Standard remesh: " + self.loop_fallback
        self.result = commit_mesh(
            context,
            self.source,
            mesh,
            self.job_settings.hide_input,
            self.surface if retain_surface else None,
            mesh_signature(mesh, self.source.vertex_groups) if retain_surface else "",
        )
        self.report_mesh(mesh)
        return {"FINISHED"}

    def report_mesh(self, mesh):
        message = f"{self.input_count} input faces → {len(mesh.polygons)} output faces"
        if self.job_settings.face_set_loops and mesh.get("b_remesh_loop_result"):
            message += ". " + mesh["b_remesh_loop_result"]
        side = mesh.get("b_remesh_mirror_source")
        if side:
            message += f". Mirrored the {side} source shape onto the opposite half"
        if mesh.get("b_remesh_mirrored_topology"):
            message += ". The two source sides had different topology"
        self.report({"INFO"}, message)

    def finish_surface(self, context, engine):
        if self.cage is not None:
            bpy.data.meshes.remove(self.cage)
            self.cage = None
        self.region_job = False
        mesh = remesh_surface(
            context, self.source, self.surface, self.job_settings, self.target, engine
        )
        result = self.finish_mesh(context, mesh, retain_surface=True)
        self.cleanup(context)
        return result

    def plan_painted_layout(self, engine):
        source, target, settings = self.surface, self.target, self.job_settings
        source_count = len(source.polygons)
        progress.report(0.14, "Fitting painted borders")
        self.region_job = True
        self.cage = source.copy()
        fit_regions(source, self.cage, settings, engine)
        progress.report(0.23, "Planning and building quad rows")
        rebuild_painted_mesh(self.cage, settings, target)
        planned = len(self.cage.polygons)
        tolerance = max(1, round(target * 0.01)) if settings.adapt_count else 0
        if not self.editor and abs(planned - target) <= tolerance:
            return True
        # When the constrained chart layout is larger than the source,
        # coarsen the input grid directly.
        if target < source_count and planned > 1.5 * source_count:
            bpy.data.meshes.remove(self.cage)
            self.cage = source.copy()
        else:
            sample_surface(source, self.cage)
            join_uv_samples(self.cage)
        fit_regions(source, self.cage, settings, engine, fair_guides=False, target=target)
        if target < source_count <= len(self.cage.polygons):
            bpy.data.meshes.remove(self.cage)
            self.cage = source.copy()
            fit_regions(source, self.cage, settings, engine, target=target)
        return False

    def invoke(self, context, event):
        self._interactive = True
        if self.editor or not context.scene.feature_remesh_settings.mirror:
            return self.execute(context)
        if not context.area or context.area.type != "VIEW_3D":
            self.report({"WARNING"}, "Choose the mirror side in a 3D viewport.")
            return {"CANCELLED"}
        region = (context.region if context.region.type == "WINDOW" else
                  next(r for r in context.area.regions if r.type == "WINDOW"))
        with context.temp_override(region=region):
            self._picker = mirror_picker.begin(context)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        global _running_job
        try:
            engine = executable(context)
            self.source = context.active_object
            self.restore_sculpt = self.source.mode == "SCULPT"
            if self.restore_sculpt:
                bpy.ops.object.mode_set(mode="OBJECT")
            if not self.source.data.polygons:
                raise ValueError("The selected mesh has no faces")
            self.directory = tempfile.TemporaryDirectory(prefix="feature-remesh-")
            folder = Path(self.directory.name)
            self.input, self.output, self.log = (
                folder / "selected.obj",
                folder / "result.obj",
                folder / "engine.log",
            )
            settings = context.scene.feature_remesh_settings
            self.job_settings = SimpleNamespace(
                **{
                    name: getattr(settings, name)
                    for name in FeatureRemeshSettings.__annotations__
                }
                | {
                    "adaptive": 100.0,
                    "adapt_count": True,
                    "plan_rows": True,
                    "follow_contours": True,
                    "hard_edges": True,
                    "guide_strength": 0.85,
                }
            )
            # Override saved scene options at the job boundary, including worker runs.
            self.job_settings.flow_lines = []
            if self.mirror_direction or (getattr(self, "_interactive", False) and not self.editor):
                for i, axis in enumerate("xyz", start=1):
                    setattr(self.job_settings, "symmetry_" + axis, abs(self.mirror_direction) == i)
                self.job_settings.mirror_one_side = bool(self.mirror_direction)
            self.job_settings.mirror_side = (1 if self.mirror_direction > 0 else
                                             -1 if self.mirror_direction < 0 else 0)
            self.job_settings.cap_matrix = {
                "BORDER": None,
                "LOCAL": np.eye(3),
                "WORLD": np.array(
                    progress.world_basis
                    if progress.world_basis is not None
                    else self.source.matrix_world.to_3x3()
                ),
            }[self.job_settings.cap_frame]
            if (
                self.job_settings.vertex_color
                and not self.source.data.color_attributes.active_color
            ):
                raise ValueError(
                    "Choose an active mesh color attribute for painted density, or turn off Use Vertex Color."
                )
            target = (
                context.scene.feature_remesh_target
                or (len(self.source.data.polygons) + 1) // 2
            )
            self.target = target
            self.input_count = len(self.source.data.polygons)
            self.cage = None
            self.field_job = False
            self.region_job = False
            self.loop_fallback = ""
            self.surface = self.source.data
            reference = self.source.feature_remesh_surface
            if (
                reference
                and not self.surface.shape_keys
                and self.source.feature_remesh_signature
                == mesh_signature(self.surface, self.source.vertex_groups)
            ):
                self.surface = reference
            source_mesh = self.surface
            if not bpy.app.background and not self.editor:
                self.snapshot = mesh_signature(self.source.data, self.source.vertex_groups)
                self.surface_snapshot = (
                    mesh_signature(source_mesh, self.source.vertex_groups)
                    if reference == source_mesh
                    else self.snapshot
                )
                self.worker = RemeshJob(folder)
                self.worker.start(self, engine)
                _running_job = self.worker
                self.timer = context.window_manager.event_timer_add(
                    0.15, window=context.window
                )
                if not getattr(self, "_already_modal", False):
                    context.window_manager.modal_handler_add(self)
                self.redraw(context)
                return {"RUNNING_MODAL"}
            self.errors = self.log.open("wb")
            source_count = len(source_mesh.polygons)
            if self.job_settings.face_set_loops and not self.editor:
                from .face_set_loops import build, check_options, merge_unresolvable_sets
                from .panel_curves import fit_over_budget

                mesh = fit_over_budget(self.source, source_mesh, target, engine, self.job_settings)
                if mesh is not None:
                    result = self.finish_mesh(context, mesh, retain_surface=True)
                    self.cleanup(context)
                    return result

                try:
                    check_options(source_mesh, self.job_settings)
                    prepared, merged = merge_unresolvable_sets(source_mesh, target)
                    if prepared is None:
                        mesh = build(context, self.source, source_mesh, target, self.job_settings)
                except (ValueError, RuntimeError) as issue:
                    self.loop_fallback = str(issue)
                    print(f"B-remesh face-set loops: {issue}. Using the standard solver.", flush=True)
                else:
                    if prepared is not None:
                        try:
                            progress.report(0.08, "Fitting flow to resolvable face sets")
                            mesh = remesh_surface(
                                context, self.source, prepared, self.job_settings,
                                target, engine, soft_face_sets=True,
                            )
                            mesh["b_remesh_loop_result"] = (
                                f"Face Set Flow. Merged {merged:,} undersized patches"
                            )
                        finally:
                            bpy.data.meshes.remove(prepared)
                    result = self.finish_mesh(context, mesh, retain_surface=True)
                    self.cleanup(context)
                    return result
            if not self.editor and (
                triangle_count(source_mesh) > 100_000
                or self.mirror_direction
                or (self.job_settings.face_set_loops and sum(
                    getattr(self.job_settings, "symmetry_" + axis) for axis in "xyz"
                ) == 1)
                or route_small_contour(source_mesh, self.job_settings, target)
                or (self.job_settings.guide_strength > 0 and
                    (self.job_settings.flow_lines or guided.has_flow_guides(source_mesh)))
                or (self.job_settings.vertex_color and source_count > 32)
            ):
                if source_mesh.shape_keys:
                    raise ValueError(
                        "Topology replacement requires a working mesh without shape keys."
                    )
                return self.finish_surface(context, engine)
            painted = len(set(region_labels(source_mesh))) > 1
            replanning = (
                painted
                or (
                    self.job_settings.materials
                    and source_count > 2
                    and len({p.material_index for p in source_mesh.polygons}) > 1
                )
                or (
                    source_count > 32
                    and target > source_count
                    and all(len(p.vertices) == 4 for p in source_mesh.polygons)
                )
                or (
                    source_count > 2
                    and (target < source_count or self.editor)
                    and (
                        (not self.editor and source_count > 32)
                        or target < (source_count + 1) // 2
                        or any(len(p.vertices) != 3 for p in source_mesh.polygons)
                    )
                )
            )
            progress.report(0.08, "Analyzing surface patches")
            if replanning:
                if source_mesh.shape_keys:
                    raise ValueError(
                        "Topology replacement requires a working mesh without shape keys."
                    )
                try:
                    self.cage = build_cage(
                        source_mesh, self.job_settings, target, engine
                    )
                except UnsupportedChart as issue:
                    if painted and all(
                        len(face.vertices) == 4 for face in source_mesh.polygons
                    ):
                        try:
                            ready = self.plan_painted_layout(engine)
                        except UnsupportedChart:
                            if self.editor:
                                raise
                            return self.finish_surface(context, engine)
                        if ready:
                            result = self.finish_mesh(context, self.cage)
                            self.cleanup(context)
                            return result
                    elif not self.editor and (painted or target < source_count):
                        return self.finish_surface(context, engine)
                    elif painted:
                        raise ValueError(
                            f"Could not lay out quads around the painted region. {issue}."
                        ) from issue
                    else:
                        self.field_job = target < source_count
            obj_text, self.creases, self.guides = serialize(
                self.source.data, self.job_settings
            )
            self.snapshot = obj_text
            if self.field_job:
                self.output = folder / "surface.blend"
                job = folder / "source.blend"
                worker = str(Path(__file__).with_name("surface_worker.py"))
                flags = [
                    str(int(getattr(self.job_settings, key)))
                    for key in ("hard_edges", "adapt_count", "materials", "normals")
                ]
                bpy.data.libraries.write(str(job), {source_mesh})
                if self.editor:
                    self.input.write_text(obj_text, encoding="utf-8")
                    command = [
                        engine,
                        "--blender-field",
                        str(self.input),
                        str(self.output),
                        str(target),
                        bpy.app.binary_path,
                        worker,
                        str(job),
                        *flags,
                    ]
                else:
                    command = [
                        bpy.app.binary_path,
                        "--background",
                        "--factory-startup",
                        "--threads",
                        "4",
                        "--python-exit-code",
                        "1",
                        "--python",
                        worker,
                        "--",
                        str(job),
                        str(self.output),
                        str(target),
                        *flags,
                    ]
            else:
                if self.cage is not None:
                    obj_text, self.creases, self.guides = serialize(
                        self.cage, self.job_settings
                    )
                self.input.write_text(obj_text, encoding="utf-8")
                command = [
                    engine,
                    "--blender" if self.editor else "--remesh",
                    str(self.input),
                    str(self.output),
                    str(target),
                ]
            progress.report(0.33, "Running remesh engine")
            self.process = subprocess.Popen(
                command,
                stdout=subprocess.DEVNULL,
                stderr=self.errors,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if bpy.app.background:
                self.process.wait()
                result = self.finish(context)
                self.cleanup(context)
                return result
            self.timer = context.window_manager.event_timer_add(
                0.25, window=context.window
            )
            context.window_manager.modal_handler_add(self)
            return {"RUNNING_MODAL"}
        except Exception as exc:
            self.cleanup(context)
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

    def finish_worker(self, context):
        if (
            context.active_object != self.source
            or self.source.mode != "OBJECT"
            or mesh_signature(self.source.data, self.source.vertex_groups) != self.snapshot
            or (
                self.surface != self.source.data
                and mesh_signature(self.surface, self.source.vertex_groups) != self.surface_snapshot
            )
            or (
                self.job_settings.cap_frame == "WORLD"
                and not np.array_equal(
                    self.job_settings.cap_matrix,
                    np.array(self.source.matrix_world.to_3x3()),
                )
            )
        ):
            raise ValueError(
                "The source changed during this job. Run again on the updated mesh."
            )
        mesh, reference = self.worker.result(self.surface)
        self.result = commit_mesh(
            context,
            self.source,
            mesh,
            self.job_settings.hide_input,
            self.surface if reference else None,
            mesh_signature(mesh, self.source.vertex_groups) if reference else "",
        )
        self.report_mesh(mesh)
        return {"FINISHED"}

    def modal(self, context, event):
        picker = getattr(self, "_picker", None)
        if picker is not None:
            if (mirror_picker.active is not picker or context.active_object != picker.obj
                    or picker.area.type != "VIEW_3D" or event.type in {"ESC", "RIGHTMOUSE"}):
                self.cleanup(context)
                return {"CANCELLED"}
            if event.type in {"MOUSEMOVE", "LEFTMOUSE"} and not event.alt:
                direction = picker.hit(event)
                if picker.hover != direction:
                    picker.hover = direction
                    picker.area.tag_redraw()
                if event.type == "LEFTMOUSE":
                    if event.value == "PRESS" and direction:
                        mirror_picker.close()
                        self._picker = None
                        self._already_modal = True
                        self.mirror_direction = direction
                        return self.execute(context)
                    return {"RUNNING_MODAL"}
            return {"PASS_THROUGH"}
        if event.type == "ESC":
            self.cleanup(context)
            return {"CANCELLED"}
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        try:
            if getattr(self, "worker", None):
                if self.worker.read_progress():
                    self.redraw(context)
                if self.worker.process.poll() is None:
                    return {"RUNNING_MODAL"}
                result = self.finish_worker(context)
            elif self.process.poll() is None:
                return {"RUNNING_MODAL"}
            else:
                result = self.finish(context)
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            result = {"CANCELLED"}
        self.cleanup(context)
        return result


class FEATURE_PT_panel(bpy.types.Panel):
    bl_label = "B-remesh"
    bl_idname = "FEATURE_PT_remesh"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "B-remesh"

    def draw(self, context):
        layout = self.layout
        if mirror_picker.active is not None:
            layout.label(text="Click the mirror source side")
            layout.label(text="Esc to cancel")
            return
        if _running_job is not None:
            layout.progress(
                factor=_running_job.fraction, type="BAR", text=_running_job.label
            )
            layout.label(text="Esc to cancel")
            return
        obj = context.active_object
        if not obj or obj.type != "MESH":
            layout.label(text="Select a mesh to remesh.")
            return
        settings = context.scene.feature_remesh_settings
        action = layout.row()
        action.operator_context = "INVOKE_REGION_WIN"
        action.operator(
            "object.feature_remesh", text="<<  REMESH IT  >>"
        ).editor = False
        layout.separator()
        layout.prop(context.scene, "feature_remesh_target")
        layout.label(text="Quad count adjusts to fit the layout")
        size = layout.box()
        size.label(text="Quad Size Settings")
        size.label(text="Small quads on details, large on flats")
        size.prop(settings, "vertex_color")
        if settings.vertex_color:
            size.prop(settings, "paint_density")
        edges = layout.box()
        edges.label(text="Edge Flow")
        edges.label(text="Automatic contours and quad rows")
        edges.label(text="Hard edges detected above 45°")
        for prop in ("face_set_loops", "materials", "normals"):
            edges.prop(settings, prop)
            if prop == "face_set_loops" and settings.face_set_loops:
                edges.prop(settings, "fast_panel_cage")
        edges.prop(settings, "cap_frame")
        edges.operator("mesh.feature_select_hotspots", text="Select Crowded Constraints").metric = "CONSTRAINTS"
        edges.operator("mesh.feature_select_hotspots", text="Select Dense Geometry").metric = "DENSITY"
        edges.operator("mesh.feature_seam_issues")
        if obj.mode == "EDIT":
            edges.operator("mesh.feature_repair_seam")
        misc = layout.box()
        misc.label(text="Misc")
        misc.prop(settings, "mirror")
        misc.prop(settings, "hide_input")
        misc.operator("scene.feature_remesh_reset")
        misc.operator("object.feature_face_sets_to_materials")
        if previous_results(context):
            misc.operator(
                "object.feature_archive_previous", text="Archive Previous Results…"
            )
        transfer.draw(layout, context)
        help_path = Path(__file__).with_name("README.txt")
        if help_path.exists():
            misc.operator("wm.path_open", text="Help").filepath = str(help_path)


classes = (
    FeatureRemeshPreferences,
    FeatureRemeshSettings,
    FEATURE_OT_reset,
    FEATURE_OT_face_sets,
    FEATURE_OT_archive,
    FEATURE_OT_mark,
    FEATURE_OT_run,
    diagnostics.FEATURE_OT_select_hotspots,
    seam_repair.FEATURE_OT_seam_issues,
    seam_repair.FEATURE_OT_repair_seam,
    *transfer.classes,
    FEATURE_PT_panel,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.app.handlers.load_pre.append(mirror_picker.close)
    bpy.types.Scene.feature_remesh_target = IntProperty(
        name="Quad Count",
        default=5000,
        min=0,
        max=1000000,
        description="Requested quad count; automatic count adjustment allows a nearby conforming layout. Zero targets half the input face count",
    )
    bpy.types.Scene.feature_remesh_settings = PointerProperty(
        type=FeatureRemeshSettings
    )
    bpy.types.Object.feature_remesh_transfer_overrides = CollectionProperty(type=transfer.SourceMaterialOverride)
    bpy.types.Object.feature_remesh_appearance_overrides = CollectionProperty(type=transfer.SourceMaterialOverride)
    bpy.types.Object.feature_remesh_appearance_surface = PointerProperty(type=bpy.types.Mesh)
    bpy.types.Object.feature_remesh_transfer_surface = PointerProperty(type=bpy.types.Mesh)
    bpy.types.Object.feature_remesh_surface = PointerProperty(type=bpy.types.Mesh)
    bpy.types.Object.feature_remesh_flow_curve = PointerProperty(
        type=bpy.types.Object, poll=lambda owner, obj: obj.type == "CURVE",
        description="Surface curve that guides the orientation of the quad grid",
    )
    bpy.types.Object.feature_remesh_signature = StringProperty()
    bpy.types.Object.feature_remesh_owner = PointerProperty(type=bpy.types.Object)


def unregister():
    mirror_picker.close()
    bpy.app.handlers.load_pre.remove(mirror_picker.close)
    del bpy.types.Object.feature_remesh_flow_curve
    del bpy.types.Scene.feature_remesh_target
    del bpy.types.Scene.feature_remesh_settings
    del bpy.types.Object.feature_remesh_transfer_overrides
    del bpy.types.Object.feature_remesh_appearance_overrides
    del bpy.types.Object.feature_remesh_appearance_surface
    del bpy.types.Object.feature_remesh_transfer_surface
    del bpy.types.Object.feature_remesh_surface
    del bpy.types.Object.feature_remesh_signature
    del bpy.types.Object.feature_remesh_owner
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)

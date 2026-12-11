import math

import bpy
import gpu
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty
from bpy_extras import view3d_utils
from mathutils.bvhtree import BVHTree
from gpu_extras.batch import batch_for_shader

from .surface import Surface, face_sets, read
from .brush import FaceBrush
from .face_edit import FaceEdit
from .cleanup import CleanupRegions, surface_areas


_active = None
CLEANUP_TOOLS = {"MERGE": "Merge Between Panels", "CLEAN": "Clean Panel Islands"}


class Settings(bpy.types.PropertyGroup):
    merge_size: FloatProperty(name="Fragment Area (%)", min=0, max=100, soft_max=10, default=2,
                              precision=4, description="Maximum area of each fragment as a percentage of the largest connected Face Set on this mesh island")
    island_size: FloatProperty(name="Island Area (%)", min=0, max=100, soft_max=10, default=1,
                               precision=4, description="Maximum total enclosed island area as a percentage of the largest connected Face Set on this mesh island")
    radius: IntProperty(name="Brush Radius", subtype="PIXEL", min=1, max=500, soft_max=150, default=12)
    wire: BoolProperty(name="Show Wireframe", default=True,
                       description="Draw the visible polygon edges over this tool's preview")
    result: EnumProperty(name="Fill Result", items=[
        ("ONE", "One Face Set", "Give all eligible painted faces one new ID"),
        ("NORMALS", "By Normals", "Split eligible painted faces by neighboring face normals")])
    threshold: FloatProperty(name="Normals Threshold", min=.9, max=1, default=.9, precision=4,
                             get_transform=lambda self, value, is_set: min(1., max(.9, value)),
                             description="Blender's absolute face-normal dot threshold. Higher values split more edges")
    width: FloatProperty(name="Feature Width", subtype="DISTANCE", unit="LENGTH",
                         min=0, default=0, precision=4,
                         description="Width in world units. Zero uses 2% of the mesh diagonal")
    angle: FloatProperty(name="Minimum Turn", min=1, max=85, default=16,
                         description="Degrees of signed bend over the feature width needed to classify a strip")
    respect: BoolProperty(name="Keep Existing Borders", default=False,
                          description="Use boundaries between existing Face Sets as selection barriers")


def check_object(obj):
    if getattr(obj, "use_dynamic_topology_sculpting", False):
        raise ValueError("Disable Dyntopo to assign stable Face Sets")
    active = [m for m in obj.modifiers if m.show_viewport and
              not (m.type == "MULTIRES" and m.sculpt_levels == 0)]
    if active:
        raise ValueError("Disable viewport modifiers or use a base mesh copy. Picking uses original faces")
    if not obj.data.is_editable:
        raise ValueError("This mesh is read-only")


def write_groups(obj, selected, groups=None, initial_ids=None):
    """Commit only selected faces. Return the number of newly assigned sets."""
    if not np.any(selected):
        return 0
    mesh = obj.data
    values = face_sets(mesh)
    if groups is None:
        assignment, count = 0, 1
    else:
        ids, assignment = np.unique(groups[selected], return_inverse=True)
        count = len(ids)
        if initial_ids is not None:
            # Removing a fragment must not renumber unrelated panels after it.
            assignment = np.searchsorted(initial_ids, ids)[assignment]
    first = max(1, int(values.max(initial=0))) + 1
    if first + int(np.max(assignment)) > np.iinfo(np.int32).max:
        raise ValueError("Face Set IDs exceed the supported integer range")
    values[selected] = first + assignment
    write_values(obj, values)
    return count


def write_values(obj, values):
    mesh = obj.data
    # Re-enter sculpt to rebuild its cached per-node Face Set colors.
    sculpt = obj.mode == "SCULPT"
    if sculpt:
        bpy.ops.object.mode_set(mode="OBJECT")
    try:
        attr = mesh.attributes.get(".sculpt_face_set")
        if attr is None:
            attr = mesh.attributes.new(".sculpt_face_set", "INT", "FACE")
        attr.data.foreach_set("value", values)
        mesh.update()
    finally:
        if sculpt:
            bpy.ops.object.mode_set(mode="SCULPT")


class SculptOnly:
    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == "MESH" and obj.mode == "SCULPT"


class SCULPT_OT_panel_sets_all(SculptOnly, bpy.types.Operator):
    bl_idname = "sculpt.panel_sets_all"
    bl_label = "Group All Visible Faces"
    bl_description = "Assign a new Face Set to each detected region on the visible mesh"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.sculpt_panel_sets
        try:
            check_object(obj)
            surface = Surface(obj, settings.respect)
            groups, _ = surface.segment(settings.width, settings.angle)
            count = write_groups(obj, groups >= 0, groups)
        except (ValueError, RuntimeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        if context.space_data and context.space_data.type == "VIEW_3D":
            context.space_data.overlay.show_sculpt_face_sets = True
        self.report({"INFO"}, f"Assigned {count} Face Sets")
        return {"FINISHED"}


class SCULPT_OT_panel_sets_pick(SculptOnly, bpy.types.Operator):
    bl_idname = "sculpt.panel_sets_pick"
    bl_label = "Pick Panel"
    bl_description = "Preview a connected region, adjust the pick, and press Enter to create a Face Set"
    bl_options = {"UNDO"}
    workflow: EnumProperty(items=[("PICK", "Pick", ""), ("EDIT", "Edit", ""), ("FILL", "Fill", "")],
                           options={"HIDDEN", "SKIP_SAVE"}, default="PICK")
    initialize_normals: BoolProperty(options={"HIDDEN", "SKIP_SAVE"}, default=False)

    @classmethod
    def description(cls, context, properties):
        if properties.initialize_normals:
            return "Preview Face Sets on visible faces and adjust the normals threshold before applying"
        if properties.workflow == "EDIT":
            return "Sample a Face Set and edit its boundary, or paint an area to fill"
        if properties.workflow == "FILL":
            return "Paint the area to fill and protect any Face Sets you want to keep"
        return cls.bl_description

    def invoke(self, context, event):
        global _active
        if _active is not None:
            self.report({"INFO"}, "Finish or cancel the active Panel Sets tool first")
            return {"CANCELLED"}
        self.obj = context.active_object
        self.area = context.area
        if self.area.type != "VIEW_3D":
            self.report({"ERROR"}, "Start the picker in a 3D View")
            return {"CANCELLED"}
        self.region = next((r for r in self.area.regions if r.type == "WINDOW" and
                            r.x <= event.mouse_x < r.x+r.width and r.y <= event.mouse_y < r.y+r.height), None)
        if self.region is None:
            self.region = next(r for r in self.area.regions if r.type == "WINDOW")
        self.view = self.region.data or context.space_data.region_3d
        self.settings = context.scene.sculpt_panel_sets
        if self.initialize_normals:
            self.workflow = "FILL"
            self.settings.result = "NORMALS"
        try:
            check_object(self.obj)
            mesh = self.obj.data
            if not len(mesh.polygons):
                raise ValueError("The mesh has no faces")
            if self.workflow == "PICK":
                self.surface = Surface(self.obj, self.settings.respect)
                self.width = self.settings.width or self.surface.default_width
                self.angle = self.settings.angle
                self.groups, self.kind = self.surface.segment(self.width, self.angle)
                self.hidden = self.surface.hidden
                xyz = self.surface.xyz
            else:
                self.edit = FaceEdit(mesh)
                self.hidden = self.edit.hidden
                xyz = read(mesh.vertices, "co", 3)
        except (ValueError, RuntimeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        count = len(self.hidden)
        self.blocked = np.zeros(count, bool)
        self.selected = np.zeros(count, bool)
        self.base = self.selected.copy()
        self.overrides = np.zeros(count, np.int8)
        self.tool = "REGION" if self.workflow == "PICK" else "FACE"
        self.hover_preview = self.workflow == "PICK"
        self.anchors = {}
        self.fallback = {}
        self.region_state = {}
        self.staged = np.zeros(count, np.int32)
        self.stage_count = 0
        self.staged_batch = None
        self.hover = -1
        self.hover_groups = ()
        self.hover_faces = np.empty(0, dtype=np.intp)
        self.batch = None
        self.mask_batch = None
        self.normal_batch = None
        self.normal_groups = None
        self.initial_ids = None
        self.cleanup_tool = None
        self.cleanup_passes = []
        self.cleanup_areas = None
        self.target_id = None
        self.protected = set()
        self.protect_mode = False
        self.pending = None
        self.mouse = None
        self.last_fill_settings = (self.settings.result, self.settings.threshold)
        self.status = ""
        self.sampling = False
        self.first_point = None
        self.drawing = False
        self.mask_mode = self.workflow == "FILL"
        self.last_xy = None
        mesh = self.obj.data
        mesh.calc_loop_triangles()
        self.tris = read(mesh.loop_triangles, "vertices", 3, np.int32)
        self.faces = read(mesh.loop_triangles, "polygon_index", dtype=np.int32)
        self.inverse = self.obj.matrix_world.inverted()
        self.pick_tree = None
        if self.hidden.any():
            visible = ~self.hidden[self.faces]
            if not visible.any():
                self.report({"INFO"}, "All faces are hidden")
                return {"CANCELLED"}
            self.pick_faces = self.faces[visible]
            self.pick_tree = BVHTree.FromPolygons(xyz, self.tris[visible], all_triangles=True)
        self.shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        self.color_shader = gpu.shader.from_builtin("FLAT_COLOR")
        self.xyz = xyz
        self.brush = FaceBrush(mesh, self.hidden)
        angles = np.linspace(0, 2*math.pi, 65)
        circle = np.column_stack((np.cos(angles), np.sin(angles), np.zeros_like(angles))).astype(np.float32)
        self.circle = batch_for_shader(self.shader, "LINE_STRIP", {"pos": circle})
        fmt = gpu.types.GPUVertFormat()
        fmt.attr_add(id="pos", comp_type="F32", len=3, fetch_mode="FLOAT")
        self.buffer = gpu.types.GPUVertBuf(format=fmt, len=len(xyz))
        self.buffer.attr_fill(id="pos", data=xyz)
        self.wire_batch = None
        self.handler = bpy.types.SpaceView3D.draw_handler_add(self.draw_overlay, (), "WINDOW", "POST_VIEW")
        self.cursor_handler = bpy.types.SpaceView3D.draw_handler_add(self.draw_cursor, (), "WINDOW", "POST_PIXEL")
        self.timer = context.window_manager.event_timer_add(.12, window=context.window)
        _active = self
        if self.initialize_normals:
            self.blocked[:] = ~self.hidden
            self.paint_preview()
        self.header()
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def header(self):
        if self.workflow == "EDIT" and self.target_id is None:
            msg = "Click an existing Face Set to sample its color"
        elif self.workflow == "FILL":
            msg = f"Drag paint • Ctrl-drag erase • Shift-click protect/unprotect • {len(self.protected)} protected • Enter fill"
            if self.initialize_normals:
                msg = "Adjust Normals Threshold • Refine Area to edit the mask • Enter apply • Esc cancel"
            if self.cleanup_tool:
                apply = "keep pass" if self.initialize_normals else "apply cleanup"
                msg = f"Paint cleanup area • Ctrl erase • [ ] radius • Enter {apply} • Esc discard"
            if self.protect_mode:
                msg = "Click Face Sets to toggle protection • I returns to painting"
        elif self.sampling:
            msg = "Click the second shoulder" if self.first_point is not None else "Click the first shoulder"
        elif self.mask_mode:
            msg = "Mask brush • Drag paint • Ctrl-drag erase • [ ] radius • B return • C clear mask"
        elif self.tool == "FACE":
            msg = "Face brush • Click/drag add • Ctrl remove • R pick panel • B mask • [ ] radius • Enter apply"
        else:
            add = "Click/drag pick • Shift add" if self.workflow == "PICK" else "Click/drag extend"
            msg = f"Pick Panel • {add} • Ctrl remove • F face brush • B mask • [ ] radius • Enter apply"
        queued = f" • {self.stage_count} queued" if self.stage_count else ""
        self.area.header_text_set(f"{self.status}{queued}   |   {msg}")
        self.area.tag_redraw()

    def hit(self, xy):
        origin = view3d_utils.region_2d_to_origin_3d(self.region, self.view, xy)
        direction = view3d_utils.region_2d_to_vector_3d(self.region, self.view, xy)
        local = self.inverse @ origin
        ray = (self.inverse.to_3x3() @ direction).normalized()
        if self.pick_tree is not None:
            co, _, idx, _ = self.pick_tree.ray_cast(local, ray)
            return (int(self.pick_faces[idx]), self.obj.matrix_world @ co) if idx is not None else (-1, None)
        ok, co, _, face = self.obj.ray_cast(local, ray)
        return (face, self.obj.matrix_world @ co) if ok and 0 <= face < len(self.hidden) else (-1, None)

    def first_face(self, origin, direction):
        if self.pick_tree is not None:
            index = self.pick_tree.ray_cast(origin, direction)[2]
            return self.pick_faces[index] if index is not None else -1
        return self.obj.ray_cast(origin, direction)[3]

    def preview(self, face, hover_groups=()):
        self.hover = face
        self.hover_groups = hover_groups
        self.selected[:] = self.base
        if self.region_state:
            lookup = np.zeros(len(self.selected) + 1, dtype=np.int8)
            for group, include in self.region_state.items():
                lookup[group] = 1 if include else -1
            effects = lookup[self.groups]
            self.selected[effects > 0] = True
            self.selected[effects < 0] = False
        if self.hover_preview and hover_groups:
            self.selected |= np.isin(self.groups, hover_groups)
        self.selected[self.overrides > 0] = True
        self.selected[self.overrides < 0] = False
        if self.workflow == "EDIT":
            self.selected[self.blocked] = self.edit.original[self.blocked] == self.target_id
            self.paint_preview()
        else:
            self.selected[self.blocked] = False
            self.batch = self.face_batch(self.selected)
        name = {-2: "Recessed corner", -1: "Groove", 0: "Panel", 1: "Bevel",
                2: "Rounded corner", 3: "Saddle junction"}.get(int(self.kind[face])) if face >= 0 else ""
        self.status = f"{name or 'Selection'} • {int(self.selected.sum()):,} faces"
        self.header()

    def remember_selection(self):
        # Preserve hand edits under a temporary mask when changing brush.
        self.base[~self.blocked] = self.selected[~self.blocked]
        self.anchors.clear()
        self.fallback.clear()
        self.region_state.clear()
        self.overrides.fill(0)
        self.hover_preview = False

    def face_batch(self, mask):
        indices = self.tris[mask[self.faces]]
        if len(indices):
            index = gpu.types.GPUIndexBuf(type="TRIS", seq=indices)
            return gpu.types.GPUBatch(type="TRIS", buf=self.buffer, elem=index)
        return None

    def wireframe(self):
        mesh = self.obj.data
        edges = read(mesh.edges, "vertices", 2, np.int32)
        loops = read(mesh.loops, "edge_index", dtype=np.int32)
        visible = np.repeat(~self.hidden, read(mesh.polygons, "loop_total", dtype=np.int32))
        used = np.zeros(len(edges), bool)
        used[loops[visible]] = True
        edges = edges[used]
        index = gpu.types.GPUIndexBuf(type="LINES", seq=edges)
        return gpu.types.GPUBatch(type="LINES", buf=self.buffer, elem=index)

    def draw_cursor(self):
        painting = not self.sampling and (self.workflow != "EDIT" or self.target_id is not None)
        if (not painting or self.protect_mode or self.mouse is None
                or bpy.context.region != self.region or bpy.context.area != self.area):
            return
        with gpu.matrix.push_pop():
            gpu.matrix.translate((*self.mouse, 0))
            r = self.settings.radius
            gpu.matrix.scale((r, r, 1))
            self.shader.bind()
            self.shader.uniform_float("color", (1, 1, 1, 1))
            self.circle.draw(self.shader)

    def draw_overlay(self):
        if bpy.context.region != self.region or bpy.context.area != self.area:
            return
        depth, blend = gpu.state.depth_test_get(), gpu.state.blend_get()
        mask = gpu.state.depth_mask_get()
        try:
            gpu.state.blend_set("ALPHA")
            gpu.state.depth_test_set("LESS_EQUAL")
            gpu.state.depth_mask_set(False)
            with gpu.matrix.push_pop():
                gpu.matrix.multiply_matrix(self.obj.matrix_world)
                self.shader.bind()
                if self.staged_batch:
                    self.shader.uniform_float("color", (.16, .36, .95, .5))
                    self.staged_batch.draw(self.shader)
                if self.batch:
                    self.shader.uniform_float("color", (.05, .85, .62, .62))
                    self.batch.draw(self.shader)
                if self.mask_batch and not self.cleanup_tool:
                    self.shader.uniform_float("color", (.95, .12, .06, .8))
                    self.mask_batch.draw(self.shader)
                if self.normal_batch:
                    self.normal_batch.draw(self.color_shader)
                if self.cleanup_tool and self.mask_batch:
                    self.shader.bind()
                    self.shader.uniform_float("color", (.1, .9, .85, .24))
                    self.mask_batch.draw(self.shader)
                if self.settings.wire:
                    if self.wire_batch is None:
                        self.wire_batch = self.wireframe()
                    self.shader.bind()
                    self.shader.uniform_float("color", (.015, .02, .025, .52))
                    self.wire_batch.draw(self.shader)
        finally:
            gpu.state.depth_mask_set(mask)
            gpu.state.depth_test_set(depth)
            gpu.state.blend_set(blend)

    def pick_panel_active(self):
        return self.tool == "REGION" and not self.mask_mode

    def sync_pick_settings(self):
        borders_changed = self.settings.respect != self.surface.respect_sets
        if borders_changed:
            self.surface = Surface(self.obj, self.settings.respect)
        width = self.settings.width or self.surface.default_width
        angle = self.settings.angle
        if borders_changed or (width, angle) != (self.width, self.angle):
            self.width, self.angle = width, angle
            self.resegment()

    def resegment(self):
        previous = getattr(self, "groups", None)
        self.groups, self.kind = self.surface.segment(self.width, self.angle, self.blocked)
        self.region_state.clear()
        for anchor, include in self.anchors.items():
            seed = anchor
            if self.groups[anchor] < 0:
                seed = self.fallback.get(anchor, anchor)
                if self.groups[seed] < 0 and previous is not None and previous[seed] >= 0:
                    candidates = np.flatnonzero((previous == previous[seed]) & (self.groups >= 0))
                    if len(candidates):
                        delta = self.brush.centers[candidates] - self.brush.centers[anchor]
                        seed = int(candidates[np.argmin(np.einsum("ij,ij->i", delta, delta))])
                self.fallback[anchor] = seed
            else:
                self.fallback.pop(anchor, None)
            if self.groups[seed] >= 0:
                self.region_state[int(self.groups[seed])] = include
        groups = ()
        if self.hover_preview and self.pick_panel_active() and self.hover_groups:
            groups = tuple(g for g in np.unique(self.groups[self.hover_faces]) if g >= 0)
        self.preview(self.hover, groups)

    def paint_preview(self, final=True):
        if self.cleanup_tool:
            self.mask_batch = self.face_batch(self.cleanup_mask)
            if final:
                self.preview_cleanup()
        elif self.workflow == "EDIT":
            self.batch = self.face_batch(self.selected)
            self.mask_batch = self.face_batch(self.blocked)
            self.staged_batch = self.face_batch((self.edit.original == self.target_id)
                                                & ~self.selected & ~self.hidden)
        elif self.workflow == "FILL":
            self.normal_batch = None
            self.normal_groups = None
            self.selected = self.blocked & ~self.hidden
            if self.protected:
                self.selected &= ~np.isin(self.edit.original, list(self.protected))
            self.batch = self.face_batch(self.selected)
            if final and self.settings.result == "NORMALS" and self.selected.any():
                self.normal_groups = self.edit.normal_groups(self.selected, self.settings.threshold)
                if self.cleanup_passes:
                    self.initial_ids = np.unique(self.normal_groups[self.selected])
                for kind, size, mask in self.cleanup_passes:
                    regions = CleanupRegions(self.edit, self.cleanup_areas, self.normal_groups, self.selected)
                    self.normal_groups = regions.apply(kind, size, mask)
                self.color_groups()
        else:
            self.mask_batch = self.face_batch(self.blocked)
            if final:
                self.resegment()
        self.area.tag_redraw()

    def color_groups(self):
        use = self.selected[self.faces]
        ids = self.normal_groups[self.faces[use]].astype(np.uint32)
        hashed = (ids + 1) * np.uint32(2654435761)
        colors = np.empty((len(ids), 4), np.float32)
        for channel, shift in enumerate((0, 8, 16)):
            colors[:, channel] = .14 + .85 * ((hashed >> shift) & 255) / 255
        colors[:, 3] = .85
        self.normal_batch = batch_for_shader(self.color_shader, "TRIS", {
            "pos": self.xyz[self.tris[use]].reshape(-1, 3), "color": np.repeat(colors, 3, axis=0)})
        self.batch = None

    def cleanup_size(self):
        return self.settings.merge_size if self.cleanup_tool == "MERGE" else self.settings.island_size

    def preview_cleanup(self):
        self.last_cleanup_size = self.cleanup_size()
        self.normal_groups = self.cleanup_regions.apply(self.cleanup_tool, self.last_cleanup_size, self.cleanup_mask)
        self.cleanup_changed = np.count_nonzero(self.normal_groups != self.cleanup_regions.labels)
        self.color_groups()
        self.area.tag_redraw()

    def start_cleanup(self, kind):
        if self.initialize_normals:
            self.paint_preview()
            if self.normal_groups is None:
                self.report({"INFO"}, "Include faces in the normals preview first")
                return
        else:
            self.workflow = "FILL"
            self.mask_mode = True
            self.selected = ~self.hidden
            self.normal_groups = self.edit.original
            self.color_groups()
        if self.cleanup_areas is None:
            self.cleanup_areas = surface_areas(self.obj)
        self.cleanup_regions = CleanupRegions(self.edit, self.cleanup_areas, self.normal_groups, self.selected)
        self.cleanup_tool = kind
        self.cleanup_mask = np.zeros_like(self.selected)
        self.protect_mode = False
        self.last_cleanup_size = self.cleanup_size()
        self.cleanup_changed = 0
        self.header()

    def end_cleanup(self, keep):
        if not self.initialize_normals:
            self.workflow = "EDIT"
            self.mask_mode = False
            self.selected.fill(False)
            self.normal_groups = self.normal_batch = None
        elif keep:
            if self.last_cleanup_size != self.cleanup_size():
                self.preview_cleanup()
            if self.cleanup_changed:
                self.cleanup_passes.append((self.cleanup_tool, self.last_cleanup_size, self.cleanup_mask))
        else:
            self.normal_groups = self.cleanup_regions.labels
            self.color_groups()
        self.cleanup_regions = self.cleanup_mask = self.cleanup_tool = None
        self.mask_batch = None
        self.header()

    def stroke(self, xy, erase):
        radius = self.settings.radius
        self.brush.prepare(self.view.perspective_matrix @ self.obj.matrix_world, self.region.width, self.region.height)
        prev = self.last_xy or xy
        steps = max(1, math.ceil(math.dist(prev, xy) / max(1, radius * .4)))
        changed = False
        touched = []
        for i in range(1, steps + 1):
            t = i / steps
            dab = self.brush.dab((prev[0] + t*(xy[0]-prev[0]), prev[1] + t*(xy[1]-prev[1])),
                                 radius, self.hit, self.first_face)
            touched.append(dab)
        faces = np.unique(np.concatenate(touched))
        if self.mask_mode:
            mask = self.blocked
            if self.cleanup_tool:
                faces = faces[self.selected[faces]]
                mask = self.cleanup_mask
            changed = np.any(mask[faces] == erase)
            if changed:
                mask[faces] = not erase
                self.paint_preview(final=False)
        elif self.tool == "FACE":
            faces = faces[~self.blocked[faces]]
            if np.any(self.selected[faces] == erase):
                self.selected[faces] = not erase
                self.overrides[faces] = -1 if erase else 1
                self.update_membership()
        else:
            unique, first = np.unique(self.groups[faces], return_index=True)
            if unique.size and self.overrides.any():
                changed_groups = unique[unique >= 0]
                reset = (self.overrides != 0) & np.isin(self.groups, changed_groups)
                if reset.any():
                    self.overrides[reset] = 0
                    changed = True
            for group, index in zip(unique, first):
                if group < 0 or self.region_state.get(group) == (not erase):
                    continue
                if group in self.region_state:
                    for seed in list(self.anchors):
                        if self.groups[self.fallback.get(seed, seed)] == group:
                            del self.anchors[seed]
                            self.fallback.pop(seed, None)
                self.anchors[int(faces[index])] = not erase
                self.region_state[group] = not erase
                changed = True
            if changed:
                self.preview(self.hit(xy)[0])
        self.last_xy = xy

    def update_membership(self):
        if self.workflow == "EDIT":
            self.paint_preview()
        else:
            self.batch = self.face_batch(self.selected)
        self.status = f"{int(self.selected.sum()):,} faces"
        self.header()

    def finish_mask(self):
        self.mask_batch = self.face_batch(self.blocked) if self.workflow != "FILL" else None
        if self.workflow == "FILL":
            self.paint_preview()
        elif hasattr(self, "surface"):
            self.resegment()
        else:
            self.selected[:] = self.base
            self.selected[self.overrides > 0] = True
            self.selected[self.overrides < 0] = False
            self.selected[self.blocked] = self.edit.original[self.blocked] == self.target_id
            self.update_membership()

    def cancel(self, context):
        global _active
        if getattr(self, "handler", None) is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self.handler, "WINDOW")
            bpy.types.SpaceView3D.draw_handler_remove(self.cursor_handler, "WINDOW")
            context.window_manager.event_timer_remove(self.timer)
            self.handler = None
        _active = None
        self.area.header_text_set(None)
        self.area.tag_redraw()

    def finish(self, context):
        if self.cleanup_tool and not self.initialize_normals:
            if self.last_cleanup_size != self.cleanup_size():
                self.preview_cleanup()
            if not self.cleanup_changed:
                self.report({"INFO"}, "No faces would change. Adjust the mask or area threshold")
                return {"RUNNING_MODAL"}
            write_values(self.obj, self.normal_groups)
        elif self.workflow == "EDIT":
            if self.target_id is None:
                self.report({"INFO"}, "Sample a Face Set first")
                return {"RUNNING_MODAL"}
            values = self.edit.edited_values(self.target_id, self.selected)
            if np.array_equal(values, self.edit.original):
                self.cancel(context)
                return {"CANCELLED"}
            write_values(self.obj, values)
        elif self.workflow == "FILL":
            self.paint_preview()
            if not self.selected.any():
                self.report({"INFO"}, "Paint faces outside the protected sets first")
                return {"RUNNING_MODAL"}
            write_groups(self.obj, self.selected, self.normal_groups,
                         self.initial_ids if self.cleanup_passes else None)
        else:
            if self.selected.any():
                self.stage_count += 1
                self.staged[self.selected] = self.stage_count
            if not self.stage_count:
                return {"RUNNING_MODAL"}
            write_groups(self.obj, self.staged > 0, self.staged)
        self.area.spaces.active.overlay.show_sculpt_face_sets = True
        self.cancel(context)
        return {"FINISHED"}

    def action(self, context, action):
        if action == "APPLY" and not (self.cleanup_tool and self.initialize_normals):
            try:
                return self.finish(context)
            except (ValueError, RuntimeError) as error:
                self.cancel(context)
                self.report({"ERROR"}, str(error))
                return {"CANCELLED"}
        if self.cleanup_tool:
            if action in {"APPLY", "CANCEL"}:
                self.end_cleanup(action == "APPLY")
            elif action in {"CLEAR", "ALL"}:
                self.cleanup_mask[:] = self.selected if action == "ALL" else False
                self.paint_preview()
            return {"RUNNING_MODAL"}
        if action in CLEANUP_TOOLS and (self.initialize_normals or
                                        (self.workflow == "EDIT" and self.target_id is None)):
            self.start_cleanup(action)
            return {"RUNNING_MODAL"}
        if action == "UNDO_PASS" and self.cleanup_passes:
            self.cleanup_passes.pop()
            self.paint_preview()
            return {"RUNNING_MODAL"}
        if action == "CANCEL":
            self.cancel(context)
            return {"CANCELLED"}
        if action == "PAINT_AREA" and self.workflow == "EDIT" and self.target_id is None:
            self.workflow = "FILL"
            self.mask_mode = True
            self.settings.result = "ONE"
            self.paint_preview()
        if action in {"MASK", "REGION", "FACE"}:
            if self.workflow == "EDIT" and self.target_id is None:
                return {"RUNNING_MODAL"}
            if self.hover_preview and self.hover >= 0:
                self.preview(-1)
            self.sampling = False
            if action == "MASK":
                self.mask_mode = not self.mask_mode
            else:
                self.mask_mode = False
                if action == "REGION" and not hasattr(self, "surface"):
                    self.surface = Surface(self.obj, self.settings.respect)
                    self.width = self.settings.width or self.surface.default_width
                    self.angle = self.settings.angle
                    self.resegment()
                self.tool = action
        if action == "PROTECT":
            self.protect_mode = not self.protect_mode
        if action in {"CLEAR", "ALL"}:
            self.blocked[:] = ~self.hidden if action == "ALL" else False
            self.finish_mask()
        if action in {"GROW", "SHRINK"} and self.target_id is not None:
            self.remember_selection()
            self.edit.resize(self.selected, action == "GROW")
            self.base[~self.blocked] = self.selected[~self.blocked]
            self.finish_mask()
        self.header()
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if context.active_object != self.obj or self.obj.mode != "SCULPT":
            self.cancel(context)
            return {"CANCELLED"}
        if self.pick_panel_active() and not self.drawing and (event.type == "TIMER" or event.value == "PRESS"):
            self.sync_pick_settings()
        if event.type == "TIMER":
            if self.pending:
                action, self.pending = self.pending, None
                return self.action(context, action)
            current = (self.settings.result, self.settings.threshold)
            if self.cleanup_tool:
                if self.last_cleanup_size != self.cleanup_size() and not self.drawing:
                    self.preview_cleanup()
            elif self.workflow == "FILL" and self.last_fill_settings != current and not self.drawing:
                self.last_fill_settings = current
                self.paint_preview()
            return {"PASS_THROUGH"}
        if event.type == "ESC" and event.value == "PRESS":
            return self.action(context, "CANCEL")
        xy = (event.mouse_x-self.region.x, event.mouse_y-self.region.y)
        inside = 0 <= xy[0] < self.region.width and 0 <= xy[1] < self.region.height
        for r in self.area.regions:
            if (r.type == "UI" and r.width > 1 and r.x <= event.mouse_x < r.x+r.width
                    and r.y <= event.mouse_y < r.y+r.height):
                inside = False
        self.mouse = xy if inside else None
        if self.drawing and event.type == "LEFTMOUSE" and event.value == "RELEASE":
            if inside and xy != self.last_xy:
                self.stroke(xy, event.ctrl)
            self.drawing = False
            self.last_xy = None
            if self.mask_mode:
                self.finish_mask()
            return {"RUNNING_MODAL"}
        if not inside:
            self.last_xy = None
            return {"PASS_THROUGH"}
        if event.type == "RIGHTMOUSE" and event.value == "PRESS":
            return self.action(context, "CANCEL")
        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "TRACKPADPAN", "TRACKPADZOOM"}:
            return {"PASS_THROUGH"}
        if event.type == "MOUSEMOVE":
            if self.drawing:
                self.stroke(xy, event.ctrl)
            elif self.hover_preview and self.tool == "REGION" and not self.mask_mode and not self.sampling:
                face, _ = self.hit(xy)
                self.brush.prepare(self.view.perspective_matrix @ self.obj.matrix_world, self.region.width, self.region.height)
                self.hover_faces = self.brush.dab(xy, self.settings.radius, self.hit, self.first_face)
                groups = tuple(g for g in np.unique(self.groups[self.hover_faces]) if g >= 0)
                if groups != self.hover_groups:
                    self.preview(face, groups)
            self.area.tag_redraw()
        if event.value != "PRESS":
            return {"RUNNING_MODAL"}
        if self.drawing:
            return {"RUNNING_MODAL"}
        if event.type in {"RET", "NUMPAD_ENTER"} and not self.drawing:
            return self.action(context, "APPLY")
        if event.type == "V":
            self.settings.wire = not self.settings.wire
            self.area.tag_redraw()
        if event.type == "LEFTMOUSE":
            face, co = self.hit(xy)
            if self.workflow == "FILL" and not self.cleanup_tool and (self.protect_mode or event.shift):
                if face >= 0:
                    ident = int(self.edit.original[face])
                    self.protected.symmetric_difference_update({ident})
                    self.staged_batch = self.face_batch(np.isin(self.edit.original, list(self.protected)) & ~self.hidden)
                    self.paint_preview()
                    self.header()
            elif self.workflow == "EDIT" and self.target_id is None:
                if face >= 0:
                    self.target_id = int(self.edit.original[face])
                    self.selected = (self.edit.original == self.target_id) & ~self.hidden
                    self.base[:] = self.selected
                    self.paint_preview()
                    self.header()
            elif self.sampling:
                if face < 0:
                    return {"RUNNING_MODAL"}
                if self.first_point is None:
                    self.first_point = co
                else:
                    distance = (self.first_point - co).length
                    if distance > 0:
                        self.settings.width = distance
                        self.sampling = False
                        self.sync_pick_settings()
                self.header()
            else:
                if not self.mask_mode:
                    if self.hover_preview:
                        self.hover_preview = False
                        self.preview(-1)
                    if self.tool == "REGION" and self.workflow == "PICK" and not (event.ctrl or event.shift) and face >= 0:
                        self.base.fill(False)
                        self.overrides.fill(0)
                        self.region_state.clear()
                        self.anchors.clear()
                        self.fallback.clear()
                        self.preview(-1)
                self.drawing = True
                self.stroke(xy, event.ctrl)
        elif event.type == "I" and self.workflow == "FILL":
            return self.action(context, "PROTECT")
        elif event.type in {"EQUAL", "NUMPAD_PLUS", "MINUS", "NUMPAD_MINUS"} and self.workflow == "EDIT":
            return self.action(context, "GROW" if event.type in {"EQUAL", "NUMPAD_PLUS"} else "SHRINK")
        elif event.type == "SPACE" and self.workflow == "PICK" and not self.drawing:
            if self.selected.any():
                self.stage_count += 1
                self.staged[self.selected] = self.stage_count
            self.base.fill(False)
            self.overrides.fill(0)
            self.anchors.clear()
            self.fallback.clear()
            self.region_state.clear()
            self.hover_preview = True
            self.staged_batch = self.face_batch(self.staged > 0)
            self.preview(-1)
        elif event.type == "W" and self.pick_panel_active():
            self.sampling = not self.sampling
            self.mask_mode = False
            self.first_point = None
            self.header()
        elif event.type in {"B", "R", "F"} and self.workflow != "FILL":
            return self.action(context, {"B": "MASK", "R": "REGION", "F": "FACE"}[event.type])
        elif event.type == "C" and (self.workflow != "EDIT" or self.target_id is not None):
            return self.action(context, "CLEAR")
        elif event.type in {"LEFT_BRACKET", "RIGHT_BRACKET"}:
            direction = 1 if event.type == "RIGHT_BRACKET" else -1
            if not event.alt or self.mask_mode or self.tool != "REGION":
                radius = self.settings.radius
                self.settings.radius = max(1, min(500, radius + direction * max(1, round(radius * .2))))
                self.area.tag_redraw()
            elif hasattr(self, "surface"):
                self.settings.angle = self.angle + 2*direction
                self.sync_pick_settings()
        return {"RUNNING_MODAL"}


class SCULPT_OT_panel_sets_action(bpy.types.Operator):
    bl_idname = "sculpt.panel_sets_action"
    bl_label = "Panel Sets Action"
    bl_options = {"INTERNAL"}
    command: bpy.props.StringProperty()

    def execute(self, context):
        if _active is None or _active.area != context.area:
            return {"CANCELLED"}
        _active.pending = self.command
        return {"FINISHED"}


class VIEW3D_PT_sculpt_panel_sets(SculptOnly, bpy.types.Panel):
    bl_label = "Sculpt Panel Sets"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Panel Sets"

    def draw(self, context):
        layout = self.layout
        settings = context.scene.sculpt_panel_sets
        active = _active if _active is not None and _active.area == context.area else None
        if active is None:
            layout.operator("sculpt.panel_sets_pick", text="Initialize by Normals").initialize_normals = True
            layout.operator("sculpt.panel_sets_pick", text="Edit Existing Face Set").workflow = "EDIT"
            layout.operator("sculpt.panel_sets_pick", text="Pick Panel").workflow = "PICK"
            return

        def button(row, label, command, depress=False):
            row.operator("sculpt.panel_sets_action", text=label, depress=depress).command = command

        def brush_settings(row):
            row.prop(settings, "radius", slider=True)
            row.prop(settings, "wire")

        if active.workflow == "FILL":
            if active.cleanup_tool:
                layout.label(text=CLEANUP_TOOLS[active.cleanup_tool])
                prop = "merge_size" if active.cleanup_tool == "MERGE" else "island_size"
                layout.prop(settings, prop, slider=True)
                layout.label(text="Paint area · Ctrl to erase")
                brush_settings(layout)
                row = layout.row(align=True)
                button(row, "Mask All in Preview", "ALL")
                button(row, "Clear Mask", "CLEAR")
                layout.label(text=f"{active.cleanup_changed:,} faces change")
                row = layout.row(align=True)
                button(row, "Keep Pass" if active.initialize_normals else "Apply Cleanup", "APPLY")
                button(row, "Discard Pass" if active.initialize_normals else "Back", "CANCEL")
                return
            elif active.initialize_normals:
                layout.label(text="Initialize by Normals")
                layout.prop(settings, "threshold", slider=True)
                for kind, title in CLEANUP_TOOLS.items():
                    button(layout, title, kind)
                if active.cleanup_passes:
                    button(layout, f"Undo Last Cleanup ({len(active.cleanup_passes)})", "UNDO_PASS")
                header, area = layout.panel("sculpt_panel_sets_refine_area", default_closed=True)
                header.label(text="Refine Area")
            else:
                layout.label(text="Paint Area and Fill")
                layout.prop(settings, "result", expand=True)
                if settings.result == "NORMALS":
                    layout.prop(settings, "threshold", slider=True)
                area = layout
            if area is not None:
                brush_settings(area)
                button(area, f"Protect Sets ({len(active.protected)})", "PROTECT", active.protect_mode)
                row = area.row(align=True)
                button(row, "Mask All Visible", "ALL")
                button(row, "Clear Mask", "CLEAR")
        elif active.workflow == "EDIT" and active.target_id is None:
            layout.label(text="Click the Face Set to edit", icon="EYEDROPPER")
            for kind, title in CLEANUP_TOOLS.items():
                button(layout, title, kind)
            button(layout, "Paint Area and Fill", "PAINT_AREA")
            button(layout, "Cancel", "CANCEL")
            return
        else:
            if active.workflow == "EDIT":
                layout.label(text=f"Editing Face Set {active.target_id}")
            button(layout, "Pick Panel", "REGION", active.pick_panel_active())
            if active.pick_panel_active():
                layout.prop(settings, "width")
                layout.prop(settings, "angle")
                layout.prop(settings, "respect")
            row = layout.row(align=True)
            button(row, "Face Brush", "FACE", active.tool == "FACE" and not active.mask_mode)
            button(row, "Mask Brush", "MASK", active.mask_mode)
            brush_settings(layout)
            if active.workflow == "EDIT":
                row = layout.row(align=True)
                button(row, "Grow One Ring", "GROW")
                button(row, "Shrink One Ring", "SHRINK")
            button(layout, "Clear Mask", "CLEAR")
        row = layout.row(align=True)
        button(row, "Apply", "APPLY")
        button(row, "Cancel", "CANCEL")


classes = (Settings, SCULPT_OT_panel_sets_pick, SCULPT_OT_panel_sets_all,
           SCULPT_OT_panel_sets_action, VIEW3D_PT_sculpt_panel_sets)


def draw_face_sets_menu(self, context):
    self.layout.separator()
    self.layout.operator("sculpt.panel_sets_pick", text="Panel Sets — Initialize by Normals").initialize_normals = True
    self.layout.operator("sculpt.panel_sets_pick", text="Panel Sets — Edit Existing Face Set").workflow = "EDIT"
    self.layout.operator("sculpt.panel_sets_pick", text="Panel Sets — Pick Panel").workflow = "PICK"
    self.layout.separator()
    self.layout.operator("sculpt.panel_sets_pick", text="Panel Sets — Paint Area and Fill").workflow = "FILL"
    self.layout.operator("sculpt.panel_sets_all", text="Panel Sets — Group All Visible Faces")


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.sculpt_panel_sets = PointerProperty(type=Settings)
    bpy.types.VIEW3D_MT_face_sets.append(draw_face_sets_menu)


def unregister():
    bpy.types.VIEW3D_MT_face_sets.remove(draw_face_sets_menu)
    del bpy.types.Scene.sculpt_panel_sets
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)

"""Transfer appearance and skinning onto a finished retopology in its rest pose."""

from contextlib import ExitStack
from math import radians

import bpy
from bpy.props import EnumProperty, FloatProperty, IntProperty, PointerProperty
from mathutils import Matrix
from mathutils.bvhtree import BVHTree

from .charts import sample_surface


def source_for(context, appearance=True):
    target = context.active_object
    selected = [o for o in context.selected_objects if o != target and o.type == "MESH"]
    if len(selected) > 1:
        raise ValueError("Select one source mesh and make the retopology active")
    owner = target.feature_remesh_owner
    source = selected[0] if selected else owner
    if source and (selected or not appearance or not (
            source.feature_remesh_appearance_surface or source.feature_remesh_transfer_surface)):
        transform = None if source == owner else source.matrix_world.inverted() @ target.matrix_world
        return source.data, [s.material for s in source.material_slots], transform, source
    holder = source or target
    original = holder.feature_remesh_appearance_surface if appearance else None
    mesh = original or holder.feature_remesh_transfer_surface or holder.feature_remesh_surface
    if mesh is None or mesh == target.data:
        raise ValueError("Select the source mesh first, then Shift-select the retopology")
    materials = list(mesh.materials)
    overrides = holder.feature_remesh_appearance_overrides if original else holder.feature_remesh_transfer_overrides
    for override in overrides:
        if override.index < len(materials):
            materials[override.index] = override.material
    return mesh, materials, None, None


def draw(layout, context):
    box = layout.box()
    box.label(text="Retopology Transfer")
    if context.active_object.mode != "OBJECT":
        box.label(text="Switch to Object Mode to transfer")
        return
    try:
        mesh, _, _, obj = source_for(context)
    except (ValueError, RuntimeError) as exc:
        box.label(text=str(exc))
        return
    box.label(text=f"Source · {obj.name if obj else mesh.name}")
    box.operator("object.feature_reapply_textures")
    box.operator("object.feature_bake_textures")
    box.operator("object.feature_transfer_weights")


def replace_slots(mesh, materials):
    mesh.materials.clear()
    for mat in materials:
        mesh.materials.append(mat)


def apply_transfer(operator, context, mode):
    target = context.active_object
    work = None
    try:
        source, materials, transform, source_object = source_for(context, appearance=mode != "WEIGHTS")
        if not source.polygons or not target.data.polygons:
            raise ValueError("Both meshes need faces")
        if mode == "WEIGHTS" and not any(v.groups for v in source.vertices):
            raise ValueError("The source mesh has no vertex weights")
        if mode != "WEIGHTS" and not any(materials):
            raise ValueError("The source mesh has no assigned materials")
        work = target.data.copy()
        with ExitStack() as rollback:
            if mode == "BAKE":
                material = bake(context, source, materials, source_object, target, work, transform,
                                int(operator.resolution), operator.distance, rollback)
                replace_slots(work, [material])
            else:
                if mode == "TEXTURES":
                    replace_slots(work, materials)
                sampler = bpy.data.objects.new("B-remesh rest surface", source)
                try:
                    context.scene.collection.objects.link(sampler)
                    tree = BVHTree.FromObject(sampler, context.evaluated_depsgraph_get(), deform=False)
                    adjusted = sample_surface(source, work, transfer=mode, to_source=transform,
                                              face_tree=tree, has_groups=mode == "WEIGHTS")
                finally:
                    bpy.data.objects.remove(sampler, do_unlink=True)
            old = target.data
            target.data = work
            work = None
            if mode != "WEIGHTS":
                for slot in target.material_slots:
                    slot.link = "DATA"
            rollback.pop_all()
            if old.users == 0:
                bpy.data.meshes.remove(old)
        message = {"BAKE": "Baked and packed five maps on the new UV layout",
                   "TEXTURES": "Reapplied source materials and UV maps",
                   "WEIGHTS": "Transferred vertex weights by group name"}[mode]
        if mode == "TEXTURES" and adjusted:
            message += f". Approximated UVs on {adjusted:,} faces. Bake for detail across seams"
        operator.report({"INFO"}, message)
        return {"FINISHED"}
    except (ValueError, RuntimeError) as exc:
        operator.report({"ERROR"}, str(exc))
        return {"CANCELLED"}
    finally:
        if work is not None:
            bpy.data.meshes.remove(work)


class ResultAction:
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        from . import _running_job
        obj = context.active_object
        return (_running_job is None and obj is not None and obj.type == "MESH" and
                obj.mode == "OBJECT" and obj.is_editable and obj.data.is_editable)


class FEATURE_OT_reapply_textures(ResultAction, bpy.types.Operator):
    bl_idname = "object.feature_reapply_textures"
    bl_label = "Reapply Textures"
    bl_description = "Project the source UV maps and reuse its assigned materials and images"

    def execute(self, context):
        return apply_transfer(self, context, "TEXTURES")


class FEATURE_OT_transfer_weights(ResultAction, bpy.types.Operator):
    bl_idname = "object.feature_transfer_weights"
    bl_label = "Transfer Weights"
    bl_description = "Interpolate source weights onto the result in rest position, matching vertex groups by name"

    def execute(self, context):
        return apply_transfer(self, context, "WEIGHTS")


class FEATURE_OT_bake_textures(ResultAction, bpy.types.Operator):
    bl_idname = "object.feature_bake_textures"
    bl_label = "Bake to New UV Layout"
    bl_description = "Bake base color, roughness, metallic, alpha and tangent normals into packed images"

    resolution: EnumProperty(name="Map Size", items=[(str(n), f"{n} × {n}", "") for n in
                                                      (256, 512, 1024, 2048, 4096)], default="1024")
    distance: FloatProperty(name="Projection Distance", subtype="DISTANCE", min=0, default=0,
                            description="Ray cage extrusion in scene units. Zero estimates it from the result edge spacing")

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        return apply_transfer(self, context, "BAKE")


class SourceMaterialOverride(bpy.types.PropertyGroup):
    index: IntProperty()
    material: PointerProperty(type=bpy.types.Material)


classes = (SourceMaterialOverride, FEATURE_OT_reapply_textures, FEATURE_OT_transfer_weights, FEATURE_OT_bake_textures)


def bake_sources(cleanup, src, materials):
    copies = {}
    sources = []
    for slot, original in zip(src.material_slots, materials):
        if original is None:
            continue
        if original not in copies:
            mat = original.copy()
            cleanup.callback(bpy.data.materials.remove, mat, do_unlink=True)
            mat.use_nodes = True
            tree = mat.node_tree
            output = tree.get_output_node("CYCLES")
            links = output.inputs["Surface"].links if output else ()
            node = links[0].from_node if links else None
            if node is None or node.type != "BSDF_PRINCIPLED":
                raise ValueError(f"{original.name} needs a Principled BSDF connected to Material Output for the five-map bake")
            if not original.use_nodes:
                node.inputs["Base Color"].default_value = original.diffuse_color
                node.inputs["Roughness"].default_value = original.roughness
                node.inputs["Metallic"].default_value = original.metallic
            emission = tree.nodes.new("ShaderNodeEmission")
            sources.append((tree, output, node, emission))
            copies[original] = mat
        slot.link = "OBJECT"
        slot.material = copies[original]
    return sources


def emit_channel(sources, channel):
    for tree, output, node, emission in sources:
        inp = node.inputs[channel]
        color = emission.inputs["Color"]
        for link in list(color.links):
            tree.links.remove(link)
        if inp.is_linked:
            tree.links.new(inp.links[0].from_socket, color)
        else:
            value = inp.default_value
            color.default_value = (value, value, value, 1) if isinstance(value, float) else value
        tree.links.new(emission.outputs[0], output.inputs["Surface"])


def projection_distance(dst):
    import numpy as np
    from .guided import values

    work = dst.data
    xyz = values(work.vertices, "co", np.float32, 3)
    edges = values(work.edges, "vertices", np.int32, 2)
    deltas = (xyz[edges[:, 1]] - xyz[edges[:, 0]]) @ np.asarray(dst.matrix_world.to_3x3()).T
    return max(1e-6, float(np.median(np.linalg.norm(deltas, axis=1))) * .5)


def validate_atlas(mesh, name):
    import numpy as np
    from .guided import values

    uv = values(mesh.uv_layers[name].uv, "vector", np.float32, 2)
    if not np.isfinite(uv).all() or uv.min() < -1e-5 or uv.max() > 1.00001:
        raise ValueError("Could not pack the bake UV islands inside the image tile")
    mesh.calc_loop_triangles()
    corners = values(mesh.loop_triangles, "loops", np.int32, 3)
    a, b, c = uv[corners].transpose(1, 0, 2)
    ab, ac = b - a, c - a
    area = np.abs(ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]).sum() * .5
    if area < 1e-8:
        raise ValueError("The bake UV islands have no usable area")


def bake(context, source, materials, source_object, target, work, transform, size, distance, rollback):
    """Bake on temporary objects in an isolated scene using rest meshes."""
    previous_uv = work.get("b_remesh_bake_uv", "")
    if previous_uv not in work.uv_layers and len(work.uv_layers) >= 8:
        raise ValueError("Free one of the eight UV slots on the result to create a bake layout")
    if any(p.material_index >= len(materials) or materials[p.material_index] is None
           for p in source.polygons):
        raise ValueError("Assign a material to every source face before baking")
    atlas = bpy.data.materials.new(target.name + " • Baked")
    rollback.callback(bpy.data.materials.remove, atlas)
    atlas.use_nodes = True
    graph = atlas.node_tree
    shader = next(n for n in graph.nodes if n.type == "BSDF_PRINCIPLED")
    with ExitStack() as cleanup:
        scene = bpy.data.scenes.new("B-remesh bake")
        cleanup.callback(bpy.data.scenes.remove, scene)
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 1
        scene.cycles.device = "CPU"
        scene.render.bake.use_clear = True
        scene.render.bake.margin = max(2, size // 128)
        src = bpy.data.objects.new("B-remesh bake source", source)
        cleanup.callback(bpy.data.objects.remove, src, do_unlink=True)
        scene.collection.objects.link(src)
        src.matrix_world = source_object.matrix_world if source_object else target.matrix_world
        src.color = (source_object or target).color
        dst = bpy.data.objects.new("B-remesh bake target", work)
        cleanup.callback(bpy.data.objects.remove, dst, do_unlink=True)
        scene.collection.objects.link(dst)
        dst.matrix_world = target.matrix_world if transform is not None else src.matrix_world
        sources = bake_sources(cleanup, src, materials)
        replace_slots(work, [atlas])
        uv = work.uv_layers.get(previous_uv)
        if uv is None:
            uv = work.uv_layers.new(name="B-remesh Bake", do_init=False)
        if uv is None:
            raise ValueError("Could not allocate a new UV map")
        work.uv_layers.active = uv
        uv.active_render = True
        uv_node = graph.nodes.new("ShaderNodeUVMap")
        uv_name = uv.name
        work["b_remesh_bake_uv"] = uv_name
        uv_node.uv_map = uv_name
        uv_node.location = (-780, 0)
        window = context.window
        previous_scene, previous_layer = window.scene, window.view_layer
        def restore_window():
            window.scene = previous_scene
            window.view_layer = previous_layer
        cleanup.callback(restore_window)
        window.scene = scene
        view = scene.view_layers[0]
        view.objects.active = dst
        dst.select_set(True, view_layer=view)
        with context.temp_override(scene=scene, view_layer=view, active_object=dst, object=dst,
                                   selected_objects=[dst], selected_editable_objects=[dst]):
            bpy.ops.object.mode_set(mode="EDIT")
            try:
                bpy.ops.mesh.select_all(action="SELECT")
                # A fixed fraction per island can exceed the entire tile on dense
                # hard-surface meshes. Blender then leaves the raw planar projection.
                if "FINISHED" not in bpy.ops.uv.smart_project(angle_limit=radians(66),
                        island_margin=min(2 * scene.render.bake.margin / size,
                                          .05 / len(work.polygons) ** .5), margin_method="SCALED"):
                    raise ValueError("Could not unwrap the retopology")
            finally:
                bpy.ops.object.mode_set(mode="OBJECT")
        validate_atlas(work, uv_name)
        if not distance:
            distance = projection_distance(dst)
        # Blender extrudes the ray origin in target-local units and limits the
        # ray length in world units. Give the bake target a unit-scale frame.
        world = dst.matrix_world.copy()
        frame = world.to_quaternion().to_matrix().to_4x4()
        if world.is_negative:
            frame = frame @ Matrix.Scale(-1, 4, (1, 0, 0))
        frame.translation = world.translation
        bake_mesh = work.copy()
        cleanup.callback(bpy.data.meshes.remove, bake_mesh, do_unlink=True)
        bake_mesh.transform(frame.inverted() @ world)
        dst.data = bake_mesh
        cleanup.callback(setattr, dst, "data", work)
        dst.matrix_world = frame
        src.select_set(True, view_layer=view)
        view.update()
        channels = ("Normal", "Base Color", "Roughness", "Metallic", "Alpha")
        with context.temp_override(scene=scene, view_layer=view, active_object=dst, object=dst,
                                   selected_objects=[src, dst], selected_editable_objects=[src, dst]):
            for index, channel in enumerate(channels):
                image = bpy.data.images.new(f"{atlas.name} • {channel}", width=size, height=size,
                                            alpha=channel == "Base Color")
                rollback.callback(bpy.data.images.remove, image, do_unlink=True)
                if channel != "Base Color":
                    image.colorspace_settings.name = "Non-Color"
                texture = graph.nodes.new("ShaderNodeTexImage")
                texture.image = image
                texture.label = channel
                texture.location = (-490, 300 - 290 * index)
                graph.links.new(uv_node.outputs["UV"], texture.inputs["Vector"])
                graph.nodes.active = texture
                if channel != "Normal":
                    emit_channel(sources, channel)
                status = bpy.ops.object.bake(type="NORMAL" if channel == "Normal" else "EMIT",
                    use_selected_to_active=True, cage_extrusion=distance, max_ray_distance=2 * distance,
                    normal_space="TANGENT", uv_layer=uv_name)
                if "FINISHED" not in status:
                    raise ValueError(f"Could not bake {channel}")
                if channel == "Base Color":
                    # The emission pass is opaque even for a black or transparent
                    # source material. Uncovered pixels retain the clear alpha.
                    import numpy as np
                    pixels = np.empty(len(image.pixels), dtype=np.float32)
                    image.pixels.foreach_get(pixels)
                    if not pixels[3::4].any():
                        raise ValueError("Bake rays missed the source. Check mesh alignment and projection distance")
                    del pixels
                image.pack()
                if channel == "Normal":
                    normal = graph.nodes.new("ShaderNodeNormalMap")
                    normal.uv_map = uv_name
                    normal.location = (-160, 320)
                    graph.links.new(texture.outputs["Color"], normal.inputs["Color"])
                    graph.links.new(normal.outputs["Normal"], shader.inputs["Normal"])
                else:
                    graph.links.new(texture.outputs["Color"], shader.inputs[channel])
        # Solid viewport texture display and the image editor use the active
        # image node. Leave the painted map selected when the bake finishes.
        base_color = shader.inputs["Base Color"].links[0].from_node
        for node in graph.nodes:
            node.select = node == base_color
        graph.nodes.active = base_color
    return atlas

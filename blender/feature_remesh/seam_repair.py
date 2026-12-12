"""Local repairs for a Boolean seam in Edit Mode."""

from math import sqrt

import bmesh
import bpy
from bpy.props import BoolProperty, EnumProperty, IntProperty
from mathutils.geometry import tessellate_polygon

from .bridge import GUIDE


def editable(context):
    from . import _running_job

    obj = context.active_object
    return (_running_job is None and obj and obj.type == "MESH" and obj.is_editable
            and obj.data.is_editable and obj.mode in {"EDIT", "OBJECT"})


def select_edges(context, bm, edges):
    context.tool_settings.mesh_select_mode = (False, True, False)
    bm.select_mode = {"EDGE"}
    bm.select_history.clear()
    for face in bm.faces:
        face.select = False
    for edge in bm.edges:
        edge.select = False
    for vert in bm.verts:
        vert.select = False
    for edge in edges:
        if edge.is_valid and not edge.hide:
            edge.select_set(True)
    bm.select_flush_mode()


def pinched(vert):
    """Separate face fans can touch at a single vertex even on a closed mesh."""
    return (not vert.hide and not vert.is_manifold and bool(vert.link_faces)
            and all(not e.hide and not e.is_wire and len(e.link_faces) <= 2 for e in vert.link_edges)
            and not any(f.hide for f in vert.link_faces))


class FEATURE_OT_seam_issues(bpy.types.Operator):
    bl_idname = "mesh.feature_seam_issues"
    bl_label = "Select Seam Issues"
    bl_description = "Select visible open boundaries, branching edges and edges around pinched vertices"
    bl_options = {"REGISTER", "UNDO"}

    kind: EnumProperty(name="Edges", items=(
        ("BOTH", "All Seam Issues", "Include open, branching and pinched geometry"),
        ("PINCH", "Pinched Vertices", "Select edges around separate face fans sharing a vertex"),
        ("BRANCH", "Branching", "Edges shared by three or more faces"),
        ("OPEN", "Open", "Edges with one adjacent face, including intentional openings")))

    @classmethod
    def poll(cls, context):
        return bool(editable(context))

    def execute(self, context):
        obj = context.active_object
        if obj.mode != "EDIT":
            with context.temp_override(selected_objects=[obj], selected_editable_objects=[obj]):
                bpy.ops.object.mode_set(mode="EDIT")
        bm = bmesh.from_edit_mesh(obj.data)
        boundary, branches = [], []
        for edge in bm.edges:
            if edge.hide or edge.is_manifold or edge.is_wire:
                continue
            if edge.is_boundary:
                boundary.append(edge)
            else:
                branches.append(edge)
        pinches = [v for v in bm.verts if pinched(v)]
        spokes = {e for v in pinches for e in v.link_edges}
        chosen = {"BOTH": boundary + branches + list(spokes), "OPEN": boundary,
                  "BRANCH": branches, "PINCH": spokes}
        select_edges(context, bm, chosen[self.kind])
        bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        self.report({"INFO"}, f"{len(boundary):,} open edges, {len(branches):,} branching edges, "
                    f"{len(pinches):,} pinched vertices")
        return {"FINISHED"}


def trim_branches(bm, branches):
    """Peel locally redundant faces, preferring free flaps to cutting supported rows."""
    protected = [bm.edges.layers.float.get(name) for name in ("crease_edge", "bevel_weight_edge")]
    protected.append(bm.edges.layers.bool.get(GUIDE))
    layers = [layer for layer in protected if layer is not None]

    def allowed(face):
        if face.hide or any(adj.hide for vert in face.verts for adj in vert.link_faces):
            return False
        for edge in face.edges:
            if edge.hide or edge.seam or not edge.smooth or any(edge[layer] for layer in layers):
                return False
            if len(edge.link_faces) > 2 and edge not in branches:
                return False
        return True

    faces = {f for e in branches for f in e.link_faces if allowed(f)}
    uses = {e: len(e.link_faces) for f in faces for e in f.edges}
    sizes = {f: sqrt(max(0, f.calc_area())) for f in faces}
    drop = set()
    # Work on virtual face counts. Each removal may resolve several junctions.
    for edge in sorted(branches, key=lambda e: e.index):
        while uses.get(edge, 0) > 2:
            candidates = [f for f in edge.link_faces if f in faces and f not in drop]
            if not candidates:
                break

            def score(face):
                counts = [uses[e] for e in face.edges]
                return (counts.count(2) - counts.count(1), sizes[face], face.index)

            face = min(candidates, key=score)
            drop.add(face)
            for side in face.edges:
                uses[side] -= 1
    opened = {e for f in drop for e in f.edges if uses[e] == 1}
    if drop:
        bmesh.ops.delete(bm, geom=list(drop), context="FACES")
    return len(drop), opened


def boundary_ring(seed, visited, limit):
    # Follow the reverse winding of each neighbor. A fork, hidden section
    # or inconsistent winding requires an explicit choice by the artist.
    loop = seed.link_loops[0]
    start = loop.link_loop_next.vert
    verts = []
    edge = seed
    while edge not in visited:
        visited.add(edge)
        loop = edge.link_loops[0]
        vert = loop.vert
        if (len(verts) >= limit or edge.hide or loop.face.hide or vert.hide
                or not vert.is_manifold):
            return None
        verts.append(vert)
        if vert == start:
            return verts
        other = [e for e in vert.link_edges if e != edge and e.is_boundary]
        if len(other) != 1 or other[0].link_loops[0].link_loop_next.vert != vert:
            return None
        edge = other[0]
    return None


def patch_ring(bm, verts):
    """Require a disk triangulation with no existing internal chords."""
    if len(verts) < 3:
        return []
    points = [v.co.copy() for v in verts]
    if len({tuple(p) for p in points}) != len(points):
        return []
    # Avoid putting a second lid directly over an existing sheet.
    members = set(verts)
    if any(all(v in members for v in face.verts) for vert in verts for face in vert.link_faces):
        return []
    triangles = tessellate_polygon([points])
    if len(triangles) != len(verts) - 2:
        return []
    sides = set()
    for tri in triangles:
        a, b, c = (points[i] for i in tri)
        if (b - a).cross(c - a).length_squared == 0:
            return []
        for i, j in zip(tri, (*tri[1:], tri[0])):
            if (i, j) in sides:
                return []
            sides.add((i, j))
    if (1, 0) in sides:
        triangles = [tuple(reversed(tri)) for tri in triangles]
        sides = {(j, i) for i, j in sides}
    if any((i, (i + 1) % len(verts)) not in sides for i in range(len(verts))):
        return []
    for i, j in sides:
        if (i + 1) % len(verts) == j:
            continue
        # A chord through a neighboring n-gon can become a four-face edge
        # when Blender triangulates that n-gon for the remesher.
        if (j, i) not in sides or any(verts[j] in tuple(f.verts) for f in verts[i].link_faces):
            return []
    added = [bm.faces.new([verts[i] for i in tri]) for tri in triangles]
    bmesh.ops.face_attribute_fill(bm, faces=added, use_normals=False, use_data=True)
    return added


class FEATURE_OT_repair_seam(bpy.types.Operator):
    bl_idname = "mesh.feature_repair_seam"
    bl_label = "Repair Selected Seam"
    bl_description = "Separate pinched vertices and fill small selected rims. Optionally trim extra faces"
    bl_options = {"REGISTER", "UNDO"}

    max_edges: IntProperty(name="Max Hole Edges", default=16, min=3, max=256,
                           description="Skip openings with more boundary edges than this")
    trim: BoolProperty(name="Trim Extra Faces", default=False,
                       description="Delete faces at selected branching edges, preferring loosely attached, smaller faces")

    @classmethod
    def poll(cls, context):
        return bool(editable(context) and context.mode == "EDIT_MESH" and not context.active_object.data.shape_keys)

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        mesh = context.active_object.data
        bm = bmesh.from_edit_mesh(mesh)
        bm.edges.index_update()
        bm.faces.index_update()
        selected = {e for e in bm.edges if e.select and not e.hide and not e.is_manifold and not e.is_wire}
        pinches = {v for v in bm.verts if v.select and pinched(v)}
        if not selected and not pinches:
            self.report({"INFO"}, "Select a boundary, branching edge or pinched vertex first")
            return {"CANCELLED"}
        branches = {e for e in selected if not e.is_boundary}
        removed = 0
        if self.trim and branches:
            removed, opened = trim_branches(bm, branches)
            selected.update(opened)
        remaining = {e for e in selected if e.is_valid}
        if removed:
            pinches.update(v for e in remaining for v in e.verts if pinched(v))
        splits = 0
        for vert in pinches:
            if vert.is_valid and pinched(vert):
                boundary = [e for e in vert.link_edges if e.is_boundary]
                splits += len(bmesh.utils.vert_separate(vert, boundary)) - 1
        visited = set()
        filled = 0
        for edge in sorted(remaining, key=lambda e: e.index):
            if edge.is_boundary and edge not in visited:
                ring = boundary_ring(edge, visited, self.max_edges)
                if ring and patch_ring(bm, ring):
                    filled += 1
        if not (removed or filled or splits):
            self.report({"INFO"}, "No eligible rims. Check Max Hole Edges, winding, and Trim Extra Faces")
            return {"CANCELLED"}
        unresolved = [e for e in remaining if not e.is_manifold]
        select_edges(context, bm, unresolved)
        bm.normal_update()
        bmesh.update_edit_mesh(mesh, loop_triangles=True, destructive=True)
        self.report({"INFO"}, f"Split {splits:,} vertices, removed {removed:,} faces, filled {filled:,} holes. "
                    f"{len(unresolved):,} unresolved edges selected")
        return {"FINISHED"}

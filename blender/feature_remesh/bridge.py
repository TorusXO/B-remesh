"""OBJ interchange for B-remesh. Apply the returned diagonals to a Blender mesh copy."""

from collections import Counter
from pathlib import Path

from .guided import paint_pitch

import bmesh
import bpy

GUIDE = "feature_remesh_guide"


def edge_key(a, b):
    return (min(a, b), max(a, b))


def edge_set(rings):
    return {edge_key(a, b) for ring in rings for a, b in zip(ring, ring[1:] + ring[:1])}


def numbers(values):
    return " ".join(format(value, ".9g") for value in values)


def serialize(mesh, options=None):
    rows = ["v " + numbers(v.co) for v in mesh.vertices]
    uv_indices, normal_indices = {}, {}
    rings, corner_tokens = [], []
    uv_layers = list(mesh.uv_layers)
    normals = mesh.corner_normals
    sets = mesh.attributes.get(".sculpt_face_set")
    mask = mesh.attributes.get(".sculpt_mask")
    if mask:
        rows.append("# fr-mask " + numbers(v.value for v in mask.data))
    normal_splits = options is None or options.normals
    material_borders = options is None or options.materials
    for face in mesh.polygons:
        rings.append(tuple(face.vertices))
        tokens = []
        for i in face.loop_indices:
            vertex = mesh.loops[i].vertex_index + 1
            normal = tuple(normals[i].vector) if normal_splits else (0, 0, 0)
            if normal_splits and normal not in normal_indices:
                normal_indices[normal] = len(normal_indices) + 1
                rows.append("vn " + numbers(normal))
            uv_index = ""
            if uv_layers:
                uv_key = tuple(tuple(layer.uv[i].vector) for layer in uv_layers)
                if uv_key not in uv_indices:
                    uv_indices[uv_key] = len(uv_indices) + 1
                    rows.append("vt " + numbers(uv_key[0]))
                uv_index = str(uv_indices[uv_key])
            tokens.append(
                f"{vertex}/{uv_index}/{normal_indices[normal]}"
                if normal_splits
                else (f"{vertex}/{uv_index}" if uv_index else str(vertex))
            )
        corner_tokens.append(tokens)
    surface_edges = edge_set(rings)
    creases, guides = set(), set()
    crease_attribute = mesh.attributes.get("crease_edge")
    bevel_attribute = mesh.attributes.get("bevel_weight_edge")
    guide_attribute = mesh.attributes.get(GUIDE)
    first_normal = {}
    angular = set()
    if options and options.hard_edges:
        for face in mesh.polygons:
            for index in face.loop_indices:
                edge_index = mesh.loops[index].edge_index
                other = first_normal.setdefault(edge_index, face.normal.copy())
                if other.dot(face.normal) < 0.70710678:
                    angular.add(edge_index)
    for edge in mesh.edges:
        key = edge_key(*edge.vertices)
        if key not in surface_edges:
            continue
        if (
            edge.use_edge_sharp
            or edge.index in angular
            or edge.use_seam
            or (bevel_attribute and bevel_attribute.data[edge.index].value > 0)
            or (crease_attribute and crease_attribute.data[edge.index].value > 0)
        ):
            creases.add(key)
            rows.append(f"# crease {key[0] + 1} {key[1] + 1}")
        if guide_attribute and guide_attribute.data[edge.index].value:
            guides.add(key)
            rows.append(f"l {key[0] + 1} {key[1] + 1}")
    last = None
    pitch = paint_pitch(mesh, options) if options and options.vertex_color else None
    if options:
        axes = "".join(
            axis for axis in "XYZ" if getattr(options, "symmetry_" + axis.lower())
        )
        rows.append(
            f"# fr-sizing {options.adaptive / 100} {int(options.adapt_count)} {axes}"
        )
    # Group identical OBJ state so an unrelated face cannot split an eligible pair.
    for face, tokens in sorted(
        zip(mesh.polygons, corner_tokens),
        key=lambda item: (item[0].material_index, item[0].use_smooth),
    ):
        state = (
            face.material_index if material_borders else 0,
            face.use_smooth if normal_splits else False,
        )
        if state != last:
            rows.append(f"usemtl slot_{state[0]}")
            rows.append("s " + ("1" if state[1] else "off"))
            last = state
        if pitch is not None:
            rows.append(f"# fr-density {1 / pitch[face.index] ** 2:.6g}")
        if sets:
            rows.append(f"# fr-face-set {sets.data[face.index].value}")
        rows.append("f " + " ".join(tokens))
    return "\n".join(rows) + "\n", creases, guides


def read_result(rows):
    rings, creases, guides = [], set(), set()
    for row in rows:
        if row.startswith("f "):
            rings.append(
                tuple(int(token.split("/")[0]) - 1 for token in row.split()[1:])
            )
        elif row.startswith(("# crease ", "l ")):
            crease = row.startswith("# crease ")
            indices = list(map(int, row.split()[2 if crease else 1 :]))
            (creases if crease else guides).update(
                edge_key(a - 1, b - 1) for a, b in zip(indices, indices[1:])
            )
    if not rings:
        raise ValueError("Engine returned no faces")
    return rings, creases, guides


def oriented_ring(ring):
    i = ring.index(min(ring))
    return tuple(ring[i:] + ring[:i])


def apply_refinement(mesh, rows, rings, creases, guides, input_creases, input_guides):
    if mesh.shape_keys:
        raise ValueError(
            "Apply or remove shape keys on a working copy before increasing the quad count."
        )
    positions, parents, paths = [], [], []
    parent = None
    for line in rows:
        if line.startswith("v "):
            positions.append(tuple(map(float, line.split()[1:4])))
        elif line.startswith("# fr-parent "):
            parent = int(line.split()[-1])
        elif line.startswith("f "):
            parents.append(parent)
        elif line.startswith("# fr-edge "):
            paths.append([int(i) - 1 for i in line.split()[2:]])
    source_order = sorted(mesh.polygons, key=lambda f: (f.material_index, f.use_smooth))
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        # Allocate edge attributes before taking references to edges.
        add_creases = bm.edges.layers.float.get(
            "crease_edge"
        ) or bm.edges.layers.float.new("crease_edge")
        add_guides = bm.edges.layers.bool.get(GUIDE) or bm.edges.layers.bool.new(GUIDE)
        original_faces = list(bm.faces)
        ordered = [original_faces[f.index] for f in source_order]
        vertices = list(bm.verts)
        source_edges = {edge_key(*(v.index for v in e.verts)): e for e in bm.edges}
        old_count = len(vertices)
        vertices.extend(bm.verts.new(p) for p in positions[old_count:])
        preserved = set()
        for ring, parent in zip(rings, parents, strict=True):
            source = ordered[parent]
            corners = tuple(vertices[i] for i in ring)
            if len(source.verts) == len(corners) and set(source.verts) == set(corners):
                preserved.add(source)
                continue
            face = bm.faces.new(corners, source)
            face.material_index = source.material_index
            face.smooth = source.smooth
            for loop in face.loops:
                loop.copy_from_face_interp(source, loop.vert.index < 0)
        for chain in paths:
            key = edge_key(chain[0], chain[-1])
            original = source_edges[key]
            for a, b in zip(chain, chain[1:]):
                edge = bm.edges.get((vertices[a], vertices[b]))
                if edge != original:
                    edge.copy_from(original)
                    edge = bm.edges.get((vertices[a], vertices[b]))
                    edge.seam, edge.smooth = original.seam, original.smooth
                segment = edge_key(a, b)
                if segment in creases and key not in input_creases:
                    edge[add_creases] = 1.0
                if segment in guides and key not in input_guides:
                    edge[add_guides] = True
        bmesh.ops.delete(
            bm,
            geom=[f for f in original_faces if f not in preserved],
            context="FACES_ONLY",
        )
        for chain in paths:
            edge = source_edges[edge_key(chain[0], chain[-1])]
            if not edge.link_faces:
                bm.edges.remove(edge)
        bm.normal_update()
        bm.to_mesh(mesh)
    finally:
        bm.free()


def result_mesh_from_obj(original, path, input_creases, input_guides):
    rows = Path(path).read_text(encoding="utf-8").splitlines()
    rings, creases, guides = read_result(rows)
    refined = "# fr-refined 1" in rows
    retained = edge_set(rings)
    if not refined and not (input_creases | input_guides) <= retained:
        raise ValueError("Engine result lost a protected edge")
    same_faces = not refined and Counter(map(oriented_ring, rings)) == Counter(
        oriented_ring(tuple(f.vertices)) for f in original.polygons
    )
    shared = (
        not refined
        and same_faces
        and creases == input_creases
        and guides == input_guides
    )
    result_mesh = original if shared else original.copy()
    try:
        # Dissolve on a copy so material slots, UV layers, weights and loose geometry travel with it.
        if refined:
            apply_refinement(
                result_mesh, rows, rings, creases, guides, input_creases, input_guides
            )
        elif not shared:
            bm = bmesh.new()
            try:
                bm.from_mesh(result_mesh)
                diagonals = [
                    e
                    for e in bm.edges
                    if e.link_faces
                    and edge_key(*(v.index for v in e.verts)) not in retained
                ]
                if diagonals:
                    bmesh.ops.dissolve_edges(
                        bm, edges=diagonals, use_verts=False, use_face_split=False
                    )
                expected = Counter(oriented_ring(ring) for ring in rings)
                actual = Counter(
                    oriented_ring(tuple(v.index for v in f.verts)) for f in bm.faces
                )
                if expected != actual:
                    raise ValueError(
                        "Returned topology differs from the requested dissolves"
                    )
                if diagonals:
                    bm.to_mesh(result_mesh)
            finally:
                bm.free()
            for name, kind, added in (
                ("crease_edge", "FLOAT", creases - input_creases),
                (GUIDE, "BOOLEAN", guides - input_guides),
            ):
                if added:
                    attr = result_mesh.attributes.get(
                        name
                    ) or result_mesh.attributes.new(name, kind, "EDGE")
                    for edge in result_mesh.edges:
                        if edge_key(*edge.vertices) in added:
                            attr.data[edge.index].value = 1
        if not shared:
            result_mesh.update()
        return result_mesh
    except Exception:
        if result_mesh != original and result_mesh.users == 0:
            bpy.data.meshes.remove(result_mesh)
        raise


def commit_mesh(context, source, mesh, replace_input, reference=None, signature=""):
    # A separate output can be requested explicitly. Re-running either member
    # of that pair updates the existing result, including after save and reload.
    obj = source
    if not replace_input and not source.feature_remesh_owner:
        obj = next(
            (o for o in context.view_layer.objects if o.feature_remesh_owner == source),
            None,
        )
        if obj is None:
            obj = source.copy()
            obj.feature_remesh_owner = source
            obj.name = source.name + " • Remesh"
            context.collection.objects.link(obj)
    old = obj.data
    if old != mesh:
        transfer_surface = reference or source.data
        previous_transfer = obj.feature_remesh_transfer_surface
        # Repeated in-place remeshes can change the geometric/weight reference.
        # Keep the painted original and its object-linked material slots together.
        if obj == source and obj.feature_remesh_appearance_surface is None:
            appearance = previous_transfer or source.feature_remesh_surface or transfer_surface
            if previous_transfer:
                overrides = [(s.index, s.material) for s in obj.feature_remesh_transfer_overrides]
            else:
                overrides = [(i, s.material) for i, s in enumerate(obj.material_slots) if s.link == "OBJECT"]
            for index, material in overrides:
                slot = obj.feature_remesh_appearance_overrides.add()
                slot.index, slot.material = index, material
            obj.feature_remesh_appearance_surface = appearance
        if transfer_surface != previous_transfer or transfer_surface == source.data:
            overrides = [(i, slot.material) for i, slot in enumerate(source.material_slots)
                         if slot.link == "OBJECT"]
            obj.feature_remesh_transfer_overrides.clear()
            for index, material in overrides:
                slot = obj.feature_remesh_transfer_overrides.add()
                slot.index, slot.material = index, material
            obj.feature_remesh_transfer_surface = transfer_surface
            if previous_transfer is not None and previous_transfer.users == 0:
                bpy.data.meshes.remove(previous_transfer)
    previous_reference = obj.feature_remesh_surface
    obj.feature_remesh_surface = reference
    obj.feature_remesh_signature = signature
    if (
        previous_reference is not None
        and previous_reference != old
        and previous_reference.users == 0
    ):
        bpy.data.meshes.remove(previous_reference)
    if old != mesh:
        obj.data = mesh
        if old.users == 0:
            bpy.data.meshes.remove(old)
    if obj != source:
        source.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
    return obj

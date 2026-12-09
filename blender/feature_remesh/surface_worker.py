"""Run the field-aligned remesher in an isolated, cancellable Blender process."""

import sys
from array import array
from collections import defaultdict
from math import ceil, sqrt
from pathlib import Path

import bpy
from mathutils.kdtree import KDTree


def edge_features(mesh, protect_materials, split_normals):
    incident = defaultdict(list)
    for face in mesh.polygons:
        for loop in face.loop_indices:
            incident[mesh.loops[loop].edge_index].append((face, loop))
    crease = mesh.attributes.get("crease_edge")
    bevel = mesh.attributes.get("bevel_weight_edge")
    guide = mesh.attributes.get("feature_remesh_guide")
    features = []
    for edge in mesh.edges:
        faces = incident[edge.index]
        materials = (
            frozenset(p.material_index for p, _ in faces)
            if protect_materials
            else frozenset()
        )
        material = materials if len(materials) > 1 else frozenset()
        weight = crease.data[edge.index].value if crease else 0.0
        marked = bool(guide and guide.data[edge.index].value)
        split = edge.use_edge_sharp
        if split_normals and len(faces) == 2:
            normals = []
            for f, l in faces:
                r = f.loop_start + (l - f.loop_start + 1) % f.loop_total
                normals.append(
                    {
                        mesh.loops[i].vertex_index: mesh.corner_normals[i].vector.copy()
                        for i in (l, r)
                    }
                )
            split |= any(
                (n - normals[1][v]).length_squared > 1e-8 for v, n in normals[0].items()
            )
        bw = bevel.data[edge.index].value if bevel else 0.0
        if edge.use_seam or split or weight or marked or material or bw:
            a, b = (mesh.vertices[v].co.copy() for v in edge.vertices)
            features.append((a, b, (edge.use_seam, split, weight, marked, material, bw)))
            edge.use_edge_sharp = True
    return features


def samples(a, b, step):
    n = max(1, ceil((a - b).length / step))
    for i in range(n + 1):
        yield a.lerp(b, i / n)


def feature_tree(lines, spacing):
    data = [(p, i) for i, (a, b, _) in enumerate(lines) for p in samples(a, b, spacing)]
    tree = KDTree(len(data))
    for p, i in data:
        tree.insert(p, i)
    tree.balance()
    return tree, data


def transfer_features(mesh, features, tolerance):
    if not features:
        return
    tree, source_points = feature_tree(features, tolerance / 2)
    matched = []
    has_bevel = any(len(flags)>5 and flags[5] for _,_,flags in features)
    fields = [("crease_edge","FLOAT"),("feature_remesh_guide","BOOLEAN")]
    if has_bevel:
        fields.append(("bevel_weight_edge","FLOAT"))
    for name,kind in fields:
        if mesh.attributes.get(name) is None:
            mesh.attributes.new(name,kind,"EDGE")
    # Resolve RNA pointers after adding all the layers.
    crease=mesh.attributes["crease_edge"]
    guide=mesh.attributes["feature_remesh_guide"]
    bevel=mesh.attributes.get("bevel_weight_edge")
    material_ids = defaultdict(set)
    for f in mesh.polygons:
        for l in f.loop_indices:
            material_ids[mesh.loops[l].edge_index].add(f.material_index)
    for e in mesh.edges:
        a, b = (mesh.vertices[v].co for v in e.vertices)
        _, i, d = tree.find((a + b) * 0.5)
        if d > tolerance or any(
            tree.find(p)[2] > tolerance for p in samples(a, b, tolerance)
        ):
            continue
        seam, sharp, weight, marked, materials = features[i][2][:5]
        if materials and material_ids[e.index] != materials:
            continue
        e.use_seam = seam
        e.use_edge_sharp = sharp
        crease.data[e.index].value = weight
        guide.data[e.index].value = marked
        if has_bevel:
            bevel.data[e.index].value=features[i][2][5]
        matched.append((a, b, features[i][2]))
    if matched:
        recovered, _ = feature_tree(matched, tolerance / 2)
        for p, i in source_points:
            candidates = recovered.find_range(p, tolerance)
            if not any(matched[j][2] == features[i][2] for _, j, _ in candidates):
                break
        else:
            return
    raise ValueError(
        "The target leaves no matching output edges for a protected feature. Increase Quad Count."
    )


def run():
    source_path, result_path, count, sharp, adapt, materials, normals, *preview = (
        sys.argv[sys.argv.index("--") + 1 :]
    )
    target = int(count)
    with bpy.data.libraries.load(source_path) as (available, loaded):
        loaded.meshes = available.meshes
    mesh = loaded.meshes[0]
    obj = bpy.data.objects.new("Remesh input", mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    original = len(mesh.polygons)
    edge_length = sqrt(sum(p.area for p in mesh.polygons) / target)
    features = edge_features(mesh, materials == "1", normals == "1")
    status = bpy.ops.object.quadriflow_remesh(
        mode="FACES",
        target_faces=target,
        use_mesh_symmetry=False,
        use_preserve_sharp=bool(features) or sharp == "1",
        use_preserve_boundary=True,
        preserve_attributes=True,
        seed=0,
    )
    result = obj.data
    count = len(result.polygons)
    if (
        status != {"FINISHED"}
        or count == 0
        or (target < original and count >= original)
        or any(len(p.vertices) != 4 for p in result.polygons)
    ):
        raise ValueError(
            "QuadriFlow could not retopologize this surface. Check for non-manifold edges and inconsistent face winding."
        )
    if adapt == "0" and count != target:
        raise ValueError(
            f"QuadriFlow produced {count} quads. Enable Adapt Quad Count to accept this count."
        )
    transfer_features(result, features, max(edge_length * 0.08, 1e-9))
    # Material slots are reattached to the existing datablocks in the host.
    indices = array("i", [0]) * count
    result.polygons.foreach_get("material_index", indices)
    result.materials.clear()
    result.polygons.foreach_set("material_index", indices)
    bpy.data.libraries.write(result_path, {result})
    if preview:
        with Path(preview[0]).open("w", encoding="utf-8") as file:
            for v in result.vertices:
                print("v", *v.co, file=file)
            slot = None
            for f in result.polygons:
                if slot != f.material_index:
                    slot = f.material_index
                    print("usemtl", f"slot_{slot}", file=file)
                print("f", *(i + 1 for i in f.vertices), file=file)


if __name__ == "__main__":
    run()

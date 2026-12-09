"""Exchange the working surface and artist samples with the native field solver."""

from pathlib import Path
import subprocess
import tempfile

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import barycentric_transform
from mathutils.kdtree import KDTree

FLOW_GUIDE = "b_remesh_flow_guide"


def curve_segments(context, owner):
    curve = owner.feature_remesh_flow_curve
    if curve is None:
        return []
    graph = context.evaluated_depsgraph_get()
    evaluated = curve.evaluated_get(graph)
    transform = owner.matrix_world.inverted_safe() @ evaluated.matrix_world
    # Evaluate the curve centerline, including cyclic Beziers and NURBS,
    # independent of the bevel or fill used to display the curve.
    data = evaluated.data.copy()
    temp = bpy.data.objects.new("B-remesh guide sampling", data)
    try:
        data.dimensions = "3D"
        data.extrude = data.bevel_depth = 0
        data.bevel_object = None
        data.bevel_mode = "ROUND"
        context.collection.objects.link(temp)
        evaluated_temp = temp.evaluated_get(context.evaluated_depsgraph_get())
        mesh = evaluated_temp.to_mesh()
        try:
            points = [tuple(transform @ vertex.co) for vertex in mesh.vertices]
            return [(points[e.vertices[0]], points[e.vertices[1]]) for e in mesh.edges]
        finally:
            evaluated_temp.to_mesh_clear()
    finally:
        bpy.data.objects.remove(temp, do_unlink=True)
        bpy.data.curves.remove(data)


def values(collection, name, dtype, width=1):
    data = np.empty(len(collection) * width, dtype=dtype)
    collection.foreach_get(name, data)
    return data.reshape(-1, width) if width > 1 else data


def has_flow_guides(mesh):
    attr = mesh.attributes.get(FLOW_GUIDE)
    return attr is not None and np.any(values(attr.data, "value", np.bool_))


def paint_pitch(mesh, options):
    if not options.vertex_color:
        return None
    attr = mesh.color_attributes.active_color
    rgb = values(attr.data, "color", np.float32, 4)[:, :3].clip(0, 1)
    # Linear sampling frequency. White is neutral, red is 4x and cyan is 1/4x.
    frequency = (4 - 1.5 * (rgb[:, 1] + rgb[:, 2])) / (4 - 3 * rgb[:, 0])
    pitch = np.exp(-np.log(frequency) * options.paint_density).clip(0.25, 4)
    if attr.domain == "POINT":
        pitch = pitch[values(mesh.loops, "vertex_index", np.int32)]
    starts = values(mesh.polygons, "loop_start", np.int32)
    return np.add.reduceat(pitch, starts) / np.diff(np.r_[starts, len(mesh.loops)])


def prepare_lines(mesh, options, frame, features):
    weights = np.zeros(len(mesh.edges), dtype=np.float32)
    # Region edges are soft orientation samples. The original paint still
    # supplies the discrete face labels after extraction.
    for name in (".sculpt_face_set", "material_index"):
        attr = mesh.attributes.get(name)
        if attr is None or (name == "material_index" and not options.materials):
            continue
        ids = values(attr.data, "value", np.int32)
        if ids.min() == ids.max():
            continue
        corner_edge = values(mesh.loops, "edge_index", np.int32)
        corners = np.repeat(ids, values(mesh.polygons, "loop_total", np.int32))
        lo = np.full(len(mesh.edges), np.iinfo(np.int32).max, dtype=np.int32)
        hi = np.full(len(mesh.edges), np.iinfo(np.int32).min, dtype=np.int32)
        np.minimum.at(lo, corner_edge, corners)
        np.maximum.at(hi, corner_edge, corners)
        weights[lo < hi] = 0.65
    guide = mesh.attributes.get(FLOW_GUIDE)
    if guide:
        weights[values(guide.data, "value", np.bool_)] = options.guide_strength
    lines = []
    for i in np.flatnonzero(weights):
        a, b = mesh.edges[int(i)].vertices
        lines.append(
            (
                frame @ mesh.vertices[a].co,
                frame @ mesh.vertices[b].co,
                float(weights[i]),
            )
        )
    lines.extend((frame @ a, frame @ b, 1.0) for a, b, _ in features)
    if options.guide_strength > 0:
        lines.extend(
            (frame @ Vector(a), frame @ Vector(b), options.guide_strength)
            for a, b in getattr(options, "flow_lines", ())
        )
    return lines


def sample_guides(points, lines, spacing):
    if not lines:
        return {}
    tree = KDTree(len(points))
    for i, p in enumerate(points):
        tree.insert(p, i)
    tree.balance()
    samples = {}
    for a, b, weight in lines:
        delta = b - a
        length = delta.length
        if length == 0:
            continue
        tangent = delta / length
        steps = max(1, int(np.ceil(length / (spacing * 0.22))))
        for j in range(steps + 1):
            _, i, dist = tree.find(a + delta * (j / steps))
            if dist <= spacing * 0.6 and (i not in samples or weight >= samples[i][1]):
                samples[i] = (tangent, weight)
    return samples


def solve(
    engine,
    proxy,
    target,
    sharp,
    adaptive,
    seed,
    tree,
    inverse_frame,
    pitch,
    lines,
    spacing,
):
    proxy.calc_loop_triangles()
    xyz = values(proxy.vertices, "co", np.float32, 3)
    triangles = values(proxy.loop_triangles, "vertices", np.int32, 3)
    executable = str(Path(engine).with_name("BRemeshGuided.exe"))
    with tempfile.TemporaryDirectory(prefix="bremesh-field-") as tmp:
        folder = Path(tmp)
        with (folder / "input.bin").open("wb") as file:
            np.array(
                [len(xyz), len(triangles), target, sharp, seed, round(adaptive)],
                np.int32,
            ).tofile(file)
            xyz.astype(np.float64).tofile(file)
            triangles.tofile(file)
        with subprocess.Popen(
            [executable],
            cwd=folder,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as process:
            try:
                for line in process.stdout:
                    if line.strip() == b"SAMPLES":
                        break
                else:
                    raise ValueError(
                        "The guided solver could not initialize this surface."
                    )
                points = np.fromfile(folder / "samples.bin", np.float64).reshape(-1, 3)
                relative = np.ones(len(points), dtype=np.float64)
                if pitch is not None:
                    for i, point in enumerate(points):
                        relative[i] = pitch[
                            tree.find_nearest(inverse_frame @ Vector(point))[2]
                        ]
                samples = sample_guides(points, lines, spacing)
                with (folder / "field.bin").open("wb") as file:
                    relative.tofile(file)
                    np.array([len(samples)], np.int32).tofile(file)
                    for index, (tangent, weight) in samples.items():
                        file.write(np.int32(index).tobytes())
                        file.write(np.asarray((*tangent, weight), np.float64).tobytes())
                process.communicate(b"\n")
                if process.returncode:
                    raise ValueError(
                        f"Guided quad extraction stopped (exit {process.returncode})."
                    )
            finally:
                if process.poll() is None:
                    process.kill()
        with (folder / "result.bin").open("rb") as file:
            nv, nf = np.fromfile(file, np.int32, 2)
            xyz = np.fromfile(file, np.float64, 3 * nv).reshape(-1, 3)
            faces = np.fromfile(file, np.int32, 4 * nf).reshape(-1, 4)
        if (
            not len(faces)
            or not np.isfinite(xyz).all()
            or faces.min() < 0
            or faces.max() >= nv
        ):
            raise ValueError("Guided extraction returned an invalid quad mesh.")
        mesh = bpy.data.meshes.new("Guided quads")
        try:
            mesh.from_pydata(xyz.tolist(), [], faces.tolist(), shade_flat=False)
            mesh.update()
            return mesh
        except Exception:
            bpy.data.meshes.remove(mesh)
            raise


def metric_solve(
    engine,
    proxy,
    target,
    sharp,
    adaptive,
    seed,
    tree,
    inverse_frame,
    pitch,
    lines,
    spacing,
):
    """Embed painted edge lengths into a working surface, solve, then lift by triangle."""
    xyz = values(proxy.vertices, "co", np.float32, 3).astype(np.float64)
    a, b = values(proxy.edges, "vertices", np.int32, 2).T
    proxy.calc_loop_triangles()
    triangles = values(proxy.loop_triangles, "vertices", np.int32, 3)
    freq = np.array(
        [1 / pitch[tree.find_nearest(inverse_frame @ Vector(p))[2]] for p in xyz]
    )
    freq /= np.median(freq)
    edges = xyz[b] - xyz[a]
    weight = 1 / np.maximum(np.linalg.norm(edges, axis=1), spacing * 0.02)
    n = len(xyz)
    diag = np.bincount(a, weight, n) + np.bincount(b, weight, n)
    # Slide open rims along their tangent, retaining corners. An unconstrained
    # embedding can fold a flat rim back over itself when paint reaches it.
    uses = np.bincount(values(proxy.loops, "edge_index", np.int32), minlength=len(a))
    rim_a, rim_b = a[uses == 1], b[uses == 1]
    boundary = np.unique(np.r_[rim_a, rim_b])
    tangent = np.zeros_like(xyz)
    if len(boundary):
        neighbors = {}
        for i, j in zip(rim_a, rim_b):
            neighbors.setdefault(i, []).append(j)
            neighbors.setdefault(j, []).append(i)
        for v, adjacent in neighbors.items():
            if len(adjacent) != 2:
                continue
            d = xyz[adjacent] - xyz[v]
            d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-15)
            if d[0] @ d[1] < -0.85:
                t = d[0] - d[1]
                tangent[v] = t / np.linalg.norm(t)

    def restrict(displacement):
        if len(boundary):
            t = tangent[boundary]
            displacement[boundary] = t * (t * displacement[boundary]).sum(
                axis=1, keepdims=True
            )
        return displacement

    # Fit the prescribed edge vectors in least squares. A small mass term
    # fixes translation independently on each shell. Jacobi-preconditioned CG.
    def divergence(edge):
        return np.stack(
            [
                np.bincount(b, edge[:, j], n) - np.bincount(a, edge[:, j], n)
                for j in range(3)
            ],
            axis=1,
        )

    delta = ((freq[a] + freq[b]) * 0.5 - 1)[:, None] * edges
    residual = restrict(divergence(weight[:, None] * delta))
    direction = residual / diag[:, None]
    energy = (residual * direction).sum()
    initial = energy
    shift = np.zeros_like(xyz)
    for _ in range(160):
        product = restrict(
            divergence(weight[:, None] * (direction[b] - direction[a]))
            + 0.0001 * diag[:, None] * direction
        )
        step = energy / max(float((direction * product).sum()), 1e-30)
        shift += step * direction
        residual -= step * product
        scaled = residual / diag[:, None]
        next_energy = (residual * scaled).sum()
        if next_energy <= 1e-8 * initial + 1e-20:
            break
        direction = scaled + direction * (next_energy / max(energy, 1e-30))
        energy = next_energy

    def normals(points):
        t = points[triangles]
        return np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])

    initial_normals = normals(xyz)
    for _ in range(8):
        warped = xyz + shift
        if np.all((normals(warped) * initial_normals).sum(axis=1) > 0):
            break
        shift *= 0.5
    else:
        raise ValueError("Could not embed the painted spacing on this surface.")
    tri = triangles.tolist()
    original_points = [Vector(p) for p in xyz]
    warped_points = [Vector(p) for p in warped]

    def transfer(point, index_tree, src, dst):
        hit, _, i, _ = index_tree.find_nearest(point)
        u, v, w = tri[i]
        return barycentric_transform(
            hit, src[u], src[v], src[w], dst[u], dst[v], dst[w]
        )

    forward_lines = []
    if lines:
        source_tree = BVHTree.FromPolygons(original_points, tri, all_triangles=True)
        for start, end, strength in lines:
            forward_lines.append(
                (
                    transfer(start, source_tree, original_points, warped_points),
                    transfer(end, source_tree, original_points, warped_points),
                    strength,
                )
            )
    working = proxy.copy()
    try:
        working.vertices.foreach_set("co", warped.astype(np.float32).ravel())
        working.update()
        if forward_lines:
            result = solve(
                engine,
                working,
                target,
                sharp,
                adaptive,
                seed,
                tree,
                inverse_frame,
                None,
                forward_lines,
                spacing,
            )
        else:
            obj = bpy.data.objects.new("B-remesh painted metric", working)
            try:
                bpy.context.collection.objects.link(obj)
                with bpy.context.temp_override(active_object=obj, object=obj):
                    status = bpy.ops.object.quadriflow_remesh(
                        target_faces=target,
                        use_mesh_symmetry=False,
                        use_preserve_sharp=sharp,
                        use_preserve_boundary=True,
                        smooth_normals=True,
                        seed=seed,
                    )
                if status != {"FINISHED"} or not len(obj.data.polygons):
                    raise ValueError("Could not extract quads from the painted metric.")
                result = obj.data.copy() if obj.data == working else obj.data
            finally:
                bpy.data.objects.remove(obj, do_unlink=True)
    finally:
        bpy.data.meshes.remove(working)
    try:
        metric_tree = BVHTree.FromPolygons(warped_points, tri, all_triangles=True)
        for v in result.vertices:
            v.co = transfer(v.co, metric_tree, warped_points, original_points)
        result.update()
        return result
    except Exception:
        bpy.data.meshes.remove(result)
        raise

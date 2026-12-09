import bpy
import numpy as np
from feature_remesh.surface import mesh_values, topology


def run(planned):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=64)
    obj = bpy.context.object
    mesh = obj.data

    # Offset and taper a rounded organic form. The guide winds obliquely around it.
    def deform(x, y, z):
        return (
            x * (0.78 + 0.2 * z) + 0.13 * z * z,
            y * (0.61 - 0.12 * z),
            1.17 * z + 0.12 * x,
        )

    for v in mesh.vertices:
        v.co = deform(*v.co)
    mesh.update()
    t = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    heights = 0.16 + 0.26 * np.sin(t) + 0.09 * np.cos(2 * t)
    radii = np.sqrt(1 - heights**2)
    line = np.array(
        [
            deform(x, y, z)
            for x, y, z in zip(radii * np.cos(t), radii * np.sin(t), heights)
        ]
    )
    data = bpy.data.curves.new("Organic wrap guide", "CURVE")
    data.dimensions = "3D"
    poly = data.splines.new("POLY")
    poly.points.add(len(t) - 1)
    for p, c in zip(poly.points, line):
        p.co = (*c, 1)
    poly.use_cyclic_u = True
    curve = bpy.data.objects.new("Guide", data)
    bpy.context.collection.objects.link(curve)
    obj.feature_remesh_flow_curve = curve
    settings = bpy.context.scene.feature_remesh_settings
    settings.adaptive = 0
    settings.guide_strength = 1
    settings.hard_edges = False
    bpy.context.scene.feature_remesh_target = 2500
    settings.plan_rows = planned
    assert bpy.ops.object.feature_remesh() == {"FINISHED"}
    result = obj.data
    xyz = mesh_values(result.vertices, "co", np.float32, 3)
    edges = mesh_values(result.edges, "vertices", np.int32, 2)
    degree = np.bincount(edges.ravel())
    p = xyz[edges]
    mid = p.mean(axis=1)
    unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
    nearest = np.linalg.norm(mid[:, None] - line[None, :], axis=-1).argmin(axis=1)
    close = np.linalg.norm(mid - line[nearest], axis=1) < 0.065
    tangent = unit(
        (np.roll(line, -1, axis=0) - np.roll(line, 1, axis=0))[nearest[close]]
    )
    angle = np.rad2deg(
        np.arccos(
            np.abs((unit(p[close, 1] - p[close, 0]) * tangent).sum(axis=1)).clip(0, 1)
        )
    )
    error = np.median(np.minimum(angle, 90 - angle))
    rail = result.attributes.get("b_remesh_feature_rail")
    rail_stats = None
    if rail:
        rail_edges = edges[mesh_values(rail.data, "value", np.bool_)]
        degree_rail = np.bincount(rail_edges.ravel())
        rail_stats = (
            len(rail_edges),
            np.unique(degree_rail[degree_rail > 0], return_counts=True),
        )
    print(
        "organic",
        planned,
        "count",
        len(result.polygons),
        "median tangent error",
        error,
        "four-valence",
        np.mean(degree == 4),
        "rails",
        rail_stats,
        flush=True,
    )
    assert topology(result) == {(2, 0): 1}
    if planned:
        assert rail_stats is not None and rail_stats[0] > 0, "The closed guide lost its rail"
        assert np.all(degree_rail[degree_rail > 0] == 2)
        neighbors = {}
        for a, b in rail_edges:
            neighbors.setdefault(a, []).append(b)
            neighbors.setdefault(b, []).append(a)
        reached = set()
        pending = [next(iter(neighbors))]
        while pending:
            v = pending.pop()
            if v not in reached:
                reached.add(v)
                pending.extend(neighbors[v])
        assert len(reached) == len(neighbors)
        assert (
            rail
            and len(rail_edges) > 0
            and result.attributes.get("b_remesh_source_triangle")
        )
    return error


baseline = run(False)
patch = run(True)
assert patch < 10, (patch, baseline)

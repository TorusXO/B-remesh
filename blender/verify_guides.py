"""Check a closed flow guide and a painted step through Blender's remesh operator."""

import bpy
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import feature_remesh as addon
from feature_remesh.remesh_worker import RemeshJob
from feature_remesh import guided
from feature_remesh.surface import topology


def run(with_curve=False, with_paint=False):
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=65, y_subdivisions=65, size=2)
    obj = bpy.context.object
    mesh = obj.data
    attr = mesh.color_attributes.new("Spacing", "FLOAT_COLOR", "POINT")
    color = np.ones((len(mesh.vertices), 4), dtype=np.float32)
    if with_paint:
        x = np.array([v.co.x for v in mesh.vertices])
        color[x < 0, 1:3] = 0.30
    attr.data.foreach_set("color", color.ravel())
    mesh.color_attributes.active_color = attr
    settings = bpy.context.scene.feature_remesh_settings
    settings.vertex_color = True
    settings.paint_density = 1
    settings.guide_strength = 1
    settings.adaptive = 0
    if with_curve:
        data = bpy.data.curves.new("Closed flow guide", "CURVE")
        data.dimensions = "3D"
        spline = data.splines.new("POLY")
        theta = np.arange(120) * (2 * np.pi / 120)
        spline.points.add(len(theta) - 1)
        for p, t in zip(spline.points, theta):
            p.co = (0.65 * np.cos(t), 0.43 * np.sin(t), 0, 1)
        spline.use_cyclic_u = True
        curve = bpy.data.objects.new("Eyelid guide", data)
        bpy.context.collection.objects.link(curve)
        obj.feature_remesh_flow_curve = curve
        assert len(guided.curve_segments(bpy.context, obj)) == len(theta)
    bpy.context.scene.feature_remesh_target = 1000
    if with_curve:
        # Interactive Blender serializes curve samples to a separate process.
        opts = SimpleNamespace(
            **{
                k: getattr(settings, k)
                for k in addon.FeatureRemeshSettings.__annotations__
            }
        )
        opts.flow_lines = guided.curve_segments(bpy.context, obj)
        with TemporaryDirectory() as folder:
            job = RemeshJob(Path(folder))
            try:
                job.start(
                    SimpleNamespace(
                        source=obj, surface=mesh, target=1000, job_settings=opts
                    ),
                    addon.executable(bpy.context),
                )
                job.process.wait(timeout=90)
                result, retained = job.result(mesh)
                assert retained
            finally:
                job.close()
    else:
        assert bpy.ops.object.feature_remesh() == {"FINISHED"}
        result = obj.data
    assert topology(result) == {(1, 1): 1}
    assert all(f.loop_total == 4 and f.area > 0 for f in result.polygons)
    xyz = np.array([v.co[:] for v in result.vertices])
    pairs = np.array([e.vertices[:] for e in result.edges])
    mid = xyz[pairs].mean(axis=1)
    ring = np.abs(np.hypot(mid[:, 0] / 0.65, mid[:, 1] / 0.43) - 1) < 0.085
    edge = xyz[pairs[ring, 1]] - xyz[pairs[ring, 0]]
    tangent = np.arctan2(mid[ring, 0] / 0.65**2, -mid[ring, 1] / 0.43**2)
    angle = (
        np.arccos(
            np.clip(np.cos(4 * (np.arctan2(edge[:, 1], edge[:, 0]) - tangent)), -1, 1)
        )
        / 4
    )
    counts = [
        sum(p.center.x * side > 0.15 for p in result.polygons) for side in (-1, 1)
    ]
    print(
        "Curve",
        with_curve,
        "paint",
        with_paint,
        "quads",
        len(result.polygons),
        "median tangent error (deg)",
        np.degrees(np.median(angle)),
        "left/right",
        counts,
        flush=True,
    )
    assert abs(len(result.polygons) - 1000) <= 100
    return np.degrees(np.median(angle)), counts


baseline, _ = run()
aligned, _ = run(with_curve=True)
assert aligned < baseline
_, (left, right) = run(with_paint=True)
assert left > 2 * right

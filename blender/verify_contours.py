"""Regression checks for open contour caps, flat panels, and source-confirmed starts."""

import sys

import bpy
import numpy as np
from feature_remesh.contours import opposing_rows, trace_bends
from feature_remesh.detail import extend_outline_tangents, unit
from feature_remesh.planner import (
    balance_row_widths,
    collar_cycles,
    edge_table,
    space_cage_corners,
)
from mathutils import Matrix
from mathutils.bvhtree import BVHTree


def fixture():
    x, y = np.meshgrid(np.linspace(-1, 1, 25), np.linspace(-1, 1, 17))
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    grid = np.arange(x.size).reshape(x.shape)
    cells = np.stack(
        (grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]), axis=2
    ).reshape(-1, 4)
    return points, cells


def test_caps():
    xyz, cells = fixture()
    edges, ids = edge_table(cells)
    p = xyz[edges]
    mask = (p[:, :, 1] == 0).all(axis=1) & (np.abs(p[:, :, 0]) < 0.65).all(axis=1)
    coords, quads, owners, count = collar_cycles(
        xyz, cells, edges, ids, mask, open_paths=True
    )
    assert count == 2 * mask.sum() - 2 and len(owners) == len(coords)
    new_edges, new_ids = edge_table(quads)
    uses = np.bincount(new_ids.ravel())
    assert (
        uses.max() == 2 and (uses == 1).sum() == (np.bincount(ids.ravel()) == 1).sum()
    )
    assert len(coords) - len(new_edges) + len(quads) == 1
    e = np.roll(coords[quads], -1, axis=1) - coords[quads]
    assert (np.cross(np.roll(e, 1, axis=1), e)[:, :, 2] > 0).all()


def test_corner_spacing():
    # The midpoint of a long edge nearly coincides with the face center
    # when a needle triangle becomes three cage quads.
    corners = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.04, 0.012, 0.0]])
    xyz = np.vstack(
        (corners, 0.5 * (corners + np.roll(corners, -1, axis=0)), corners.mean(axis=0))
    )
    cells = np.array([[0, 3, 6, 5], [1, 4, 6, 3], [2, 5, 6, 4]])
    edges, ids = edge_table(cells)
    counts = np.ones(len(edges), dtype=int)

    def worst(points):
        sides = np.roll(points[cells], -1, axis=1) - points[cells]
        assert (np.cross(np.roll(sides, 1, axis=1), sides)[:, :, 2] > 0).all()
        lengths = np.linalg.norm(sides, axis=2)
        return (lengths.max(axis=1) / lengths.min(axis=1)).max()

    pinned = np.arange(len(xyz)) != 6
    fitted = space_cage_corners(xyz.copy(), cells, ids, counts, pinned)
    assert worst(fitted) < 0.7 * worst(xyz)
    assert np.array_equal(fitted[pinned], xyz[pinned])

    # Inside a curved band the first two spacings differ by nearly 4:1.
    # The shared inner rail and both ends of the patch are fixed.
    theta = np.linspace(-1.1, 1.1, 25)
    radii = np.array([1.0, 1.08, 1.38, 1.55, 1.77, 2.0])
    points = np.outer(radii, np.cos(theta)), np.outer(radii, np.sin(theta))
    xyz = np.stack((*points, np.zeros_like(points[0])), axis=2).reshape(-1, 3)
    grid = np.arange(len(xyz)).reshape(len(radii), -1)
    cells = np.stack(
        (grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]), axis=2
    ).reshape(-1, 4)
    rail = np.column_stack((grid[0, :-1], grid[0, 1:]))

    class Plane:
        def walk(self, points, seeds):
            return points, seeds

    fitted, _ = balance_row_widths(
        xyz.copy(), cells, rail, rail, Plane(), np.arange(len(xyz))
    )
    spacing = np.diff(np.linalg.norm(fitted[grid[:, 6:-6]], axis=2), axis=0)
    assert (spacing > 0).all() and np.median(spacing[1] / spacing[0]) < 2.2
    boundary = np.unique(np.r_[grid[0], grid[-1], grid[:, 0], grid[:, -1]])
    assert np.array_equal(fitted[boundary], xyz[boundary])


def test_starts():
    xyz, cells = fixture()
    tri = np.vstack((cells[:, [0, 1, 2]], cells[:, [0, 2, 3]]))
    _, ids = edge_table(tri)
    order = np.argsort(ids.ravel(), kind="stable")
    counts = np.bincount(ids.ravel())
    offsets = np.r_[0, np.cumsum(counts)]
    pair = offsets[:-1][counts == 2]
    a, b = order[pair], order[pair + 1]
    left, right = a // 3, b // 3
    shared = np.column_stack((tri[left, a % 3], tri[left, (a + 1) % 3]))
    xyz[:, 2] = np.maximum(0, xyz[:, 1]) * 0.9
    normal = unit(
        np.cross(xyz[tri[:, 1]] - xyz[tri[:, 0]], xyz[tri[:, 2]] - xyz[tri[:, 0]])
    )
    true = BVHTree.FromPolygons(xyz.tolist(), tri.tolist(), all_triangles=True)
    flat = xyz.copy()
    flat[:, 2] = 0
    smooth = BVHTree.FromPolygons(flat.tolist(), tri.tolist(), all_triangles=True)

    def detect(source):
        return trace_bends(
            xyz,
            tri,
            shared,
            left,
            right,
            normal,
            source,
            Matrix.Identity(4),
            0.07,
            None,
        )

    selected = detect(true)
    assert selected.sum() == 24 and (xyz[shared[selected], 1] == 0).all()
    assert not detect(smooth).any()


def test_opposing_rows():
    xyz, cells = fixture()
    # A second parallel sheet is nearer than a single grid edge. Only the
    # first sheet contains a contour. Its transverse cage edges start skewed.
    xyz[:, 0] += 0.36 * xyz[:, 1]
    n = len(xyz)
    xyz = np.vstack((xyz, xyz + [0, 0, 0.001]))
    cells = np.vstack((cells, cells + n))
    edges, ids = edge_table(cells)
    y = xyz[edges, 1]
    rail = (y == 0).all(axis=1) & (edges[:, 0] < n)
    stop = (y == 0.375).all(axis=1) & (edges[:, 0] < n)
    desired, active = opposing_rows(xyz, cells, ids, rail, rail | stop, len(cells))
    assert active.any()
    assert not active[n:].any() and not active[xyz[:, 1] >= 0.375].any()
    assert np.array_equal(desired[edges[rail]], xyz[edges[rail]])
    # The first row on each side should move opposite its shear.
    near = (np.abs(xyz[:, 1]) == 0.125) & active
    assert near.sum() > 20
    assert ((desired[near, 0] - xyz[near, 0]) * xyz[near, 1] < 0).all()


def test_tangent_transport():
    centers = np.column_stack((np.arange(6), np.zeros((6, 2))))
    left, right = np.arange(5), np.arange(1, 6)
    guide = np.array([1, 0, 0, 0, 0, 0], dtype=complex)
    rotation = np.full(5, 1j)
    # Face frames turn between neighbors. Transport into the receiving
    # frame, decay with distance, and stop at a sharp intervening fold.
    cosine = np.array([1, 1, 0.5, 1, 1])
    result = extend_outline_tangents(
        guide, rotation, left, right, cosine, np.zeros(5, bool), centers, 2
    )
    assert np.allclose(result, [1, -1j * np.exp(-0.5), -np.exp(-1), 0, 0, 0])


test_caps()
test_corner_spacing()
test_starts()
test_opposing_rows()
test_tangent_transport()
print(
    "Open contour ends, sheet topology, signed corners and flat-source rejection passed."
)


def test_bent_panel():
    from feature_remesh.surface import indexed_mesh, mesh_values, topology

    dense = "--dense-ridge" in sys.argv
    cols, rows = (1501, 1001) if dense else (291, 153)
    x, y = np.meshgrid(np.linspace(-1, 1, cols), np.linspace(-0.65, 0.65, rows))
    # Keep the ridge on an input edge, but bend the outline in space and
    # taper it into a smooth panel near both ends.
    height = np.clip((0.95 - np.abs(x)) / 0.23, 0.0, 1.0)
    z = 0.85 * np.maximum(y, 0) * height + 0.035 * np.sin(2 * x) * np.cos(3 * y)
    y += 0.15 * np.sin(3 * x)
    xyz = np.stack((x, y, z), axis=-1).reshape(-1, 3)
    grid = np.arange(x.size).reshape(x.shape)
    cell = np.stack(
        (grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]), axis=-1
    ).reshape(-1, 4)
    triangles = np.vstack((cell[:, [0, 1, 2]], cell[:, [0, 2, 3]]))
    mesh = indexed_mesh("Curved ridge input", xyz, triangles)
    obj = bpy.data.objects.new("Curved ridge", mesh)
    bpy.context.collection.objects.link(obj)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    settings = bpy.context.scene.feature_remesh_settings
    settings.plan_rows = settings.adapt_count = settings.hard_edges = (
        settings.follow_contours
    ) = True
    target = 65536 if dense else 4000
    bpy.context.scene.feature_remesh_target = target
    assert bpy.ops.object.feature_remesh() == {"FINISHED"}
    result = obj.data
    assert result.attributes.get("b_remesh_contour"), "the outline route fell back"
    edges = mesh_values(result.edges, "vertices", np.int32, 2)
    mask = mesh_values(result.attributes["b_remesh_contour"].data, "value", np.bool_)
    points = mesh_values(result.vertices, "co", np.float32, 3)[edges[mask]]
    mid = points.mean(axis=1)
    near = np.abs(mid[:, 1] - 0.15 * np.sin(3 * mid[:, 0])) < 0.04
    bins, _ = np.histogram(mid[near, 0], bins=12, range=(-0.72, 0.72))
    print(
        "Curved open rim coverage",
        np.count_nonzero(bins),
        "/12 bins, contour edge count",
        len(points),
        flush=True,
    )
    assert np.count_nonzero(bins) >= 9
    assert topology(result) == {(1, 1): 1}
    assert abs(len(result.polygons) - target) < 0.025 * target
    corners = mesh_values(result.vertices, "co", np.float32, 3)[
        mesh_values(result.loops, "vertex_index", np.int32).reshape(-1, 4)
    ]
    sides = np.roll(corners, -1, axis=1) - corners
    turns = np.cross(np.roll(sides, 1, axis=1), sides)
    assert ((turns * turns.sum(axis=1, keepdims=True)).sum(axis=2) > 0).all()
    if dense:
        # Independent analytic tangent of the offset curves on both panels.
        # Compare at fixed positions so a denser row does not get more votes.
        u, v = np.meshgrid(np.linspace(-0.69, 0.69, 70), np.linspace(-0.19, 0.19, 18))
        u, v = u.ravel(), v.ravel()
        y = v + 0.15 * np.sin(3 * u)
        tree = BVHTree.FromObject(
            obj, bpy.context.evaluated_depsgraph_get(), deform=False
        )
        hits = [tree.ray_cast((a, b, 2), (0, 0, -1)) for a, b in zip(u, y)]
        assert all(hit[0] is not None for hit in hits)
        normals = np.array([hit[1] for hit in hits])
        tangent = np.column_stack(
            (
                np.ones_like(u),
                0.45 * np.cos(3 * u),
                0.07 * np.cos(2 * u) * np.cos(3 * v),
            )
        )
        tangent = unit(tangent - normals * (tangent * normals).sum(axis=1)[:, None])
        cross = np.cross(normals, tangent)
        edges = sides[[hit[2] for hit in hits]]
        edges = unit(
            edges
            - (edges * normals[:, None]).sum(axis=2)[:, :, None] * normals[:, None]
        )
        dots = np.maximum(
            np.abs((edges * tangent[:, None]).sum(axis=2)),
            np.abs((edges * cross[:, None]).sum(axis=2)),
        )
        angle = np.rad2deg(np.arccos(np.clip(dots, 0, 1))).mean(axis=1)
        print(
            "Ridge angle median/p90",
            np.percentile(angle, [50, 90]),
            "flat side",
            np.percentile(angle[v < 0], [50, 90]),
            flush=True,
        )


test_bent_panel()
def test_mirrored_density():
    from feature_remesh.surface import mesh_values, topology

    # Different input tessellations on the two side shells, and one shell
    # crossing the plane, exercise both mirrored copies and the welded seam.
    bpy.ops.object.select_all(action="DESELECT")
    objects = []
    for x, segments in ((-2.4, 64), (2.4, 32), (0.0, 48)):
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=segments, ring_count=24, location=(x, 0, 0)
        )
        objects.append(bpy.context.object)
    for obj in objects:
        obj.select_set(True)
    obj = objects[-1]
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.join()
    expected = topology(obj.data)
    scene = bpy.context.scene
    scene.feature_remesh_settings.symmetry_x = True
    scene.feature_remesh_settings.follow_contours = True
    scene.feature_remesh_target = 2048
    assert bpy.ops.object.feature_remesh() == {"FINISHED"}
    result = obj.data
    assert (
        result.attributes.get("b_remesh_source_triangle")
        and topology(result) == expected
    )
    xyz = mesh_values(result.vertices, "co", np.float32, 3)
    faces = mesh_values(result.loops, "vertex_index", np.int32).reshape(-1, 4)
    # Each reflected face is emitted in reverse winding. Allow distinct mesh
    # vertices to occupy the same coordinates at the original source seams.
    left, right = np.split(faces, 2)
    partner = np.full(len(xyz), -1, dtype=np.int32)
    partner[left] = right[:, ::-1]
    partner[right[:, ::-1]] = left
    assert np.array_equal(partner[left], right[:, ::-1]) and (partner >= 0).all()
    assert np.array_equal(xyz[partner], xyz * np.array([-1, 1, 1]))
    assert abs(len(faces) - 2048) <= 0.025 * 2048
    print("Mirrored shell and seam regression passed", len(faces), flush=True)


test_mirrored_density()


def test_mirror_fit():
    from feature_remesh.guided import values
    from feature_remesh.surface import indexed_mesh
    from feature_remesh.symmetry import fit_reflection

    class Planes:
        def __init__(self, height, offset):
            self.height = height
            self.offset = offset

        def walk(self, queries, parents):
            hits = queries.copy()
            hits[:, self.height] = parents * self.offset
            return hits, parents

    # Two parallel surface patches with the same rows but different heights.
    # The milder offset admits an exact mirror within the one-edge tolerance.
    for axis in range(3):
        height = (axis + 2) % 3
        points = np.roll(
            np.array([[1, 0, 0], [2, 0, 0], [2, 1, 0], [1, 1, 0]], np.float32),
            axis,
            axis=1,
        )
        mirrored = points.copy()
        mirrored[:, axis] *= -1
        xyz = np.vstack((points, mirrored))
        faces = np.array([[0, 1, 2, 3], [7, 6, 5, 4]], np.int32)
        seeds = np.r_[np.zeros(4, np.int32), np.ones(4, np.int32)]
        for offset, one_side in ((1.45, False), (3.2, False), (3.2, True)):
            mesh = indexed_mesh("Mirror fit test", xyz, faces)
            try:
                hits = [(None, None, None, distance) for distance in seeds * offset]
                try:
                    fit_reflection(
                        mesh,
                        axis,
                        1.0,
                        hits,
                        Planes(height, offset),
                        seeds.copy(),
                        one_side,
                    )
                    assert offset < 2 or one_side
                except ValueError as exc:
                    assert offset > 2 and not one_side and "Mirror One Side" in str(exc)
                    assert np.array_equal(
                        values(mesh.vertices, "co", np.float32, 3), xyz
                    )
                    continue
                result = values(mesh.vertices, "co", np.float32, 3)
                reflected = result[:4].copy()
                reflected[:, axis] *= -1
                assert np.array_equal(reflected, result[4:])
                if one_side:
                    assert np.array_equal(result, xyz)
                    assert mesh["b_remesh_mirror_source"] == "+" + "XYZ"[axis]
                else:
                    assert np.abs(result[:, height] - seeds * offset).max() <= 1
            finally:
                bpy.data.meshes.remove(mesh)


test_mirror_fit()


def test_asymmetric_islands():
    from feature_remesh.guided import values
    from feature_remesh.surface import topology

    bpy.ops.object.select_all(action="DESELECT")
    objects = []
    for x in (2.5, -2.5, -6.0):
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=40, ring_count=24, location=(x, 0, 0)
        )
        objects.append(bpy.context.object)
    # Keep the object origin on the symmetry plane after joining the shells.
    for ob in objects:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    bpy.ops.object.join()
    bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)
    ob = bpy.context.object
    source = ob.data
    pos = values(source.vertices, "co", np.float32, 3)
    layer = source.color_attributes.new("Side", "FLOAT_COLOR", "POINT")
    colors = np.column_stack(
        (pos[:, 0] > 0, 0.5 + 0.5 * pos[:, 2], pos[:, 0] < 0, np.ones(len(pos)))
    )
    layer.data.foreach_set("color", colors.astype(np.float32).ravel())
    scene = bpy.context.scene
    scene.feature_remesh_target = 2048
    settings = scene.feature_remesh_settings
    settings.symmetry_x = settings.plan_rows = settings.follow_contours = True
    settings.mirror_one_side = False
    try:
        bpy.ops.object.feature_remesh()
    except RuntimeError as exc:
        assert "Mirror One Side" in str(exc)
    assert ob.data == source
    settings.mirror_one_side = True
    assert bpy.ops.object.feature_remesh() == {"FINISHED"}
    result = ob.data
    assert result["b_remesh_mirrored_topology"] and topology(result) == {(2, 0): 2}
    xyz = values(result.vertices, "co", np.float32, 3)
    faces = values(result.loops, "vertex_index", np.int32).reshape(-1, 4)
    a, b = np.split(faces, 2)
    assert np.array_equal(xyz[a] * [-1, 1, 1], xyz[b[:, ::-1]])
    color = values(result.color_attributes["Side"].data, "color", np.float32, 4)
    assert np.allclose(color[:, 0], 1) and np.allclose(color[:, 2], 0)
    assert np.allclose(color[a], color[b[:, ::-1]], atol=1e-5)
    assert np.ptp(color[:, 1]) > 0.9
    uv = values(result.uv_layers.active.uv, "vector", np.float32, 2).reshape(-1, 4, 2)
    left, right = np.split(uv, 2)
    assert np.allclose(left, right[:, ::-1], atol=1e-4)


def test_flat_fill():
    from feature_remesh.contours import fit_panel_rows

    x, y = np.meshgrid(np.arange(29), np.arange(55))
    sheared = x + 0.55 * np.sin(y / 2.4) * np.sin(np.pi * x / 28)
    xyz = np.column_stack((sheared.ravel(), y.ravel(), np.zeros(x.size))).astype(
        np.float32
    )
    i = np.arange(x.size).reshape(x.shape)
    cells = np.stack((i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]), axis=2).reshape(
        -1, 4
    )
    n = len(xyz)
    xyz = np.vstack((xyz, xyz + np.array([0, 0, 0.001], np.float32)))
    faces = np.vstack((cells, cells + n))
    rails = np.column_stack((i[0, :-1], i[0, 1:]))

    class Sheets:
        def walk(self, p, seed):
            return p, seed

    fitted, _ = fit_panel_rows(
        xyz, faces, rails, rails, Sheets(), np.arange(len(xyz)), 1.0
    )
    assert np.array_equal(fitted[n:], xyz[n:])
    assert np.array_equal(fitted[i[:2]], xyz[i[:2]])
    core = i[17:39, 5:-5]

    def angle(points):
        delta = np.diff(points[core], axis=0)
        return np.degrees(np.arctan2(abs(delta[:, :, 0]), delta[:, :, 1])).mean()

    before, after = angle(xyz), angle(fitted)
    print(
        f"Flat-panel interior row angle {before:.2f} to {after:.2f} degrees", flush=True
    )
    assert after < 0.85 * before
    def bends(points):
        direction = unit(np.diff(points[core], axis=0))
        cosine = (direction[:-1] * direction[1:]).sum(axis=2)
        return np.percentile(np.arccos(cosine.clip(-1, 1)), 95)

    assert bends(fitted) < 0.70 * bends(xyz)

    # An axis-aligned grid can have perfect angles and still jump in width
    # at every column. Preserve the broad, intentional density gradient.
    width = np.linspace(0.65, 1.6, x.shape[1] - 1)
    width *= np.where(np.arange(len(width)) % 2, 1.32, 0.68)
    varied = xyz[:n].copy()
    varied[:, 0] = np.r_[0, np.cumsum(width)][x.ravel()]
    fitted, _ = fit_panel_rows(varied, cells, rails, rails, Sheets(), np.arange(n), 1.0)
    pitch = np.diff(fitted[i[12:-12], 0], axis=1)
    assert (pitch > 0).all() and np.array_equal(fitted[i[:2]], varied[i[:2]])
    jump = np.abs(np.diff(np.log(pitch), axis=1))
    assert np.median(jump) < 0.65 * np.median(np.abs(np.diff(np.log(width))))
    assert np.median(pitch[:, -6:]) > 1.55 * np.median(pitch[:, :6])


def test_panel_pairs():
    from feature_remesh.detail import extend_panel_pairs

    # Four triangles in a chain. Taking only the highest-scoring middle
    # diagonal creates two avoidable three-way junctions in the cage.
    left, right = np.arange(3), np.arange(1, 4)
    score = np.array([0.8, 1.0, 0.7])
    for limit, cosine, expected in (
        (2, [1, 1, 1], [0, 2]), (1, [1, 1, 1], [1]), (2, [1, 1, 0.7], [1])
    ):
        used = np.array([False, True, True, False])
        chosen = extend_panel_pairs(
            [1], np.argsort(-score), used, left, right, score, np.array(cosine), limit
        )
        assert sorted(chosen) == expected
        assert np.array_equal(np.flatnonzero(used), np.unique(np.r_[left[chosen], right[chosen]]))


def test_closed_panel_fill():
    from feature_remesh.panels import closed_regions, plan_panels
    from feature_remesh.planner import edge_keys

    x, y = np.meshgrid(np.arange(17), np.arange(13))
    xyz = np.column_stack((x.ravel(), y.ravel(), (0.002 * x**2).ravel()))
    idx = np.arange(len(xyz)).reshape(x.shape)
    cells = np.stack(
        (idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]), axis=-1
    ).reshape(-1, 4)
    tri = cells[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    rim = np.r_[idx[2, 2:14], idx[2:10, 14], idx[10, 14:2:-1], idx[10:2:-1, 2]]
    outline = np.column_stack((rim, np.roll(rim, -1)))
    gap = outline[4]
    rails = np.delete(outline, 4, axis=0)
    xyz = np.vstack((xyz, xyz + [0, 0, 0.0001]))
    faces = np.vstack((tri, tri + len(idx.ravel())))
    edges, ids = edge_table(faces)
    marked = np.isin(edge_keys(*edges.T), edge_keys(*rails.T))
    _, _, closed = closed_regions(xyz, faces, edges, ids, marked)
    assert np.array_equal(edges[closed], [np.sort(gap)])
    mask, added, triangles, quads, ends, mids, _, centers = plan_panels(xyz, faces, rails, 1.0)
    assert mask.sum() == 2 * 12 * 8 and not mask[len(tri):].any()
    assert len(quads) == 12 * 8 and not len(triangles)
    points = np.vstack((xyz, added))
    patch_edges, ids = edge_table(quads)
    uses = np.bincount(ids.ravel())
    assert np.array_equal(edge_keys(*patch_edges[uses == 1].T), np.sort(edge_keys(*outline.T)))
    # Every interior row continues through a regular vertex to the opposite rim.
    degree = np.bincount(patch_edges.ravel(), minlength=len(points))
    interior = np.setdiff1d(np.unique(quads), rim)
    assert (degree[interior] == 4).all()
    for samples in (added, mids, centers):
        assert np.allclose(samples[:, 2], np.interp(samples[:, 0], x[0], 0.002 * x[0]**2), atol=1e-6)
    assert len(mids) == len(ends)

    # An extra interval on one side of a tapered panel needs a density transition.
    xyz = xyz[:idx.size].copy()
    xyz[:, 0] *= 1 - 0.025 * xyz[:, 1]
    xyz[:, 2] = 0
    a, b, c = tri[12]
    midpoint = len(xyz)
    xyz = np.vstack((xyz, (xyz[a] + xyz[b]) * 0.5))
    tri = np.vstack((np.delete(tri, 12, axis=0), [a, midpoint, c], [midpoint, b, c]))
    edges, ids = edge_table(tri)
    rails = edges[np.bincount(ids.ravel()) == 1]
    mask, added, triangles, quads, *_ = plan_panels(xyz, tri, rails, 1.0)
    assert mask.all() and len(triangles) and len(quads) > len(tri) // 4
    points = np.vstack((xyz, added))
    keys = []
    for tiles in (triangles, quads):
        v = points[tiles]
        delta = np.roll(v, -1, axis=1) - v
        assert (np.cross(np.roll(delta, 1, axis=1), delta)[:, :, 2] > 0).all()
        keys.extend(edge_keys(tiles, np.roll(tiles, -1, axis=1)).ravel())
    edges, uses = np.unique(keys, return_counts=True)
    assert uses.max() == 2 and np.array_equal(edges[uses == 1], edge_keys(*rails.T))
    print("Closed panel rows, gap closure, sheet-local projection and tapered transitions passed.")


def test_pole_layouts():
    from feature_remesh.poles import (
        corner_grid,
        corner_sectors,
        fit_stars,
        turning_guides,
    )
    from feature_remesh.contours import align_panels
    from feature_remesh.planner import edge_keys

    def check(corners, counts, source_faces):
        boundary = np.vstack(
            [
                (1 - t) * corners[j] + t * corners[(j + 1) % len(corners)]
                for j, n in enumerate(counts)
                for t in np.arange(n) / n
            ]
        )
        rim = np.arange(len(boundary))
        _, new, tri, quad, _, _ = corner_grid(
            boundary, rim, np.ones(len(rim), bool), source_faces
        )
        points = np.vstack((boundary, new))
        keys = []
        for tiles in (tri, quad):
            side = np.roll(points[tiles], -1, axis=1) - points[tiles]
            prev = np.roll(side, 1, axis=1)
            assert (
                prev[:, :, 0] * side[:, :, 1] - prev[:, :, 1] * side[:, :, 0] > 0
            ).all()
            keys.extend(edge_keys(tiles, np.roll(tiles, -1, axis=1)).ravel())
        unique, uses = np.unique(keys, return_counts=True)
        assert uses.max() == 2 and np.array_equal(
            unique[uses == 1], np.sort(edge_keys(rim, np.roll(rim, -1)))
        )
        ends = np.r_[unique >> 32, unique & 0xFFFFFFFF].astype(int)
        return np.bincount(ends)[len(rim) :], tri

    for n in (3, 5):
        angle = np.arange(n) * 2 * np.pi / n
        degree, tri = check(
            np.column_stack((np.cos(angle), np.sin(angle))), [4] * n, 8 * n
        )
        assert (
            not len(tri)
            and (degree == n).sum() == 1
            and np.all(np.isin(degree, [4, n]))
        )
    for wide, narrow in ((3, 1), (2, 1), (3, 2), (4, 2), (5, 3)):
        xy = np.array([[0, 0], [wide, 0], [narrow, 4], [0, 4]])
        degree, tri = check(xy, [wide, 4, narrow, 4], 4 * (wide + narrow))
        assert len(tri) == (wide - narrow) % 2
        assert np.all(np.isin(degree, [3, 4, 5]))
        # Each triangle becomes a three-edge pole at shared midpoint refinement.
        assert (degree == 3).any() or len(tri)

    class Plane:
        def walk(self, p, seeds):
            return p, seeds

    angle = np.arange(10) * 2 * np.pi / 10
    ring = np.column_stack((np.cos(angle), np.sin(angle), np.zeros(10)))
    xy = np.vstack((ring, [0.28, -0.12, 0]))
    fan = np.array([[10, k, k + 1, (k + 2) % 10] for k in range(0, 10, 2)])
    edges, ids = edge_table(fan)
    fixed = np.bincount(ids.ravel()) == 1
    fitted, _ = fit_stars(
        xy, fan, edges, ids, fixed, fixed, Plane(), np.arange(len(xy))
    )
    assert np.array_equal(fitted[:10], ring) and np.linalg.norm(
        fitted[-1]
    ) < 0.5 * np.linalg.norm(xy[-1])
    assert turning_guides([(ring[0], ring[2], 1), (ring[2], ring[4], 1)])
    assert not turning_guides([(ring[0], ring[1], 1)])

    x, y = np.meshgrid(np.arange(9), np.arange(8))
    xyz = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    idx = np.arange(x.size).reshape(x.shape)
    cells = np.stack(
        (idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]), axis=-1
    ).reshape(-1, 4)
    v, a, d = idx[3, 3:6]
    c, b, e = idx[4, 3:6]
    xyz[a, 1] -= 0.15
    xyz[b, 1] += 0.15
    j = 3 * (x.shape[1] - 1) + 3
    cells[j], cells[j + 1] = [v, a, d, e], [v, e, b, c]
    edges, ids = edge_table(cells)
    arms = np.r_[idx[3, 7:3:-1], idx[3:7, 3]]
    keys = edge_keys(arms[:-1], arms[1:])
    guides = np.isin(edge_keys(*edges.T), keys)
    excess, strength, _ = corner_sectors(xyz, cells, edges, ids, guides, guides)
    assert ((excess > 0.75) & (strength > 0.5) & (cells.ravel() == v)).any()
    result, quads, ed, ids, guides, _, _ = align_panels(
        xyz, cells.copy(), edges, ids, guides, guides, Plane(), np.arange(len(xyz))
    )
    assert np.array_equal(result[arms], xyz[arms]) and np.array_equal(
        edge_keys(*ed[guides].T), np.sort(keys)
    )
    assert edge_keys(v, e) not in edge_keys(*ed.T), "The surplus corner spoke survived"
    print(
        "Corner routing, pole valence, fixed guides and all five strip transitions passed."
    )



def test_strip_density():
    from feature_remesh.planner import CageDensityError, edge_table, intervals

    # Offset the closure of a periodic quad grid by one cell. Following
    # opposite edges then carries an interval count around the whole torus.
    n = 16
    i, j = np.indices((n, n))
    u, v = 2 * np.pi * i / n, 2 * np.pi * (j + i / n) / n
    radius = 2 + 0.55 * np.cos(v)
    xyz = np.stack(
        (radius * np.cos(u), radius * np.sin(u), 0.55 * np.sin(v)), axis=-1
    ).reshape(-1, 3)
    a = np.arange(n * n).reshape(n, n)
    b = np.roll(a, -1, axis=0)
    b[-1] = np.roll(a[0], -1)
    cells = np.stack(
        (a, b, np.roll(b, -1, axis=1), np.roll(a, -1, axis=1)), axis=-1
    ).reshape(-1, 4)
    edges, ids = edge_table(cells)
    uniform = intervals(
        xyz, cells, edges, ids, len(cells), rebalance=True, check_density=True
    )
    assert (uniform == 1).all()
    try:
        intervals(
            xyz,
            cells,
            edges,
            ids,
            len(cells) * 3 // 2,
            rebalance=True,
            check_density=True,
        )
    except CageDensityError as exc:
        assert 1 < exc.factor < 1.5
    else:
        raise AssertionError(
            "A single strip took a disproportionate share of the face budget"
        )


test_strip_density()

test_pole_layouts()
test_closed_panel_fill()
test_flat_fill()
test_panel_pairs()
test_asymmetric_islands()

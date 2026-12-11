"""Viewport integration check. Run in an isolated Blender with --enable-event-simulate."""

import os
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import bpy
import numpy as np
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extension as addon
from extension.surface import face_sets

addon.register()


def run():
    win = bpy.context.window_manager.windows[0]
    area = next(a for a in win.screen.areas if a.type == "VIEW_3D")
    region = next(r for r in area.regions if r.type == "WINDOW")
    with bpy.context.temp_override(window=win, area=area, region=region):
        bpy.ops.object.mode_set(mode="SCULPT")
        view = area.spaces.active.region_3d
        view.view_rotation = Quaternion((1,0,0,0))
        view.view_distance = 8
        view.view_perspective = "ORTHO"
        area.tag_redraw()
    yield
    def key(kind, value="PRESS", point=(0,0,1), **modifiers):
        xy = location_3d_to_region_2d(region, view, Vector(point))
        win.event_simulate(type=kind, value=value, x=region.x+round(xy.x), y=region.y+round(xy.y), **modifiers)

    def invoke(workflow="PICK"):
        with bpy.context.temp_override(window=win, area=area, region=region):
            assert bpy.ops.sculpt.panel_sets_pick("INVOKE_DEFAULT", workflow=workflow) == {"RUNNING_MODAL"}

    def dab(point, **mods):
        key("LEFTMOUSE", point=point, **mods)
        key("LEFTMOUSE", "RELEASE", point, **mods)

    def button(command):
        with bpy.context.temp_override(window=win, area=area, region=region):
            assert bpy.ops.sculpt.panel_sets_action(command=command) == {"FINISHED"}

    def labels():
        return face_sets(bpy.context.view_layer.objects.active.data).tolist()

    def sidebar(expanded=False):
        layout = Mock()
        layout.row.return_value = layout
        layout.panel.return_value = (layout, layout if expanded else None)
        context = SimpleNamespace(area=area, scene=bpy.context.scene)
        addon.VIEW3D_PT_sculpt_panel_sets.draw(SimpleNamespace(layout=layout), context)
        buttons = [call.kwargs.get("text") for call in layout.operator.call_args_list]
        props = [call.args[1] for call in layout.prop.call_args_list]
        return buttons, props

    home = (["Initialize by Normals", "Edit Existing Face Set", "Pick Panel"], [])
    assert sidebar() == home
    before = labels()
    invoke()
    yield
    key("MOUSEMOVE","NOTHING")
    yield
    settings = bpy.context.scene.sculpt_panel_sets
    op = addon._active
    assert op.pick_panel_active() and op.selected.any()
    assert set(sidebar()[1]) == {"width", "angle", "respect", "radius", "wire"}
    settings.width = .15
    settings.angle = 23
    yield
    assert abs(op.width - .15) < 1e-6 and op.angle == 23 and op.selected.any()
    settings.width = 0
    settings.angle = 16
    yield
    assert op.width == op.surface.default_width
    key("B")
    key("W")
    yield
    assert not op.pick_panel_active() and not op.sampling
    key("B")
    yield
    key("LEFTMOUSE")
    yield
    key("LEFTMOUSE","RELEASE")
    key("ESC")
    yield
    assert labels() == before
    invoke()
    yield
    key("MOUSEMOVE","NOTHING")
    yield
    key("LEFTMOUSE")
    yield
    key("LEFTMOUSE","RELEASE")
    key("RET")
    yield
    result = labels()
    assert sum(a != b for a,b in zip(before, result)) == 1, (before, result)
    with bpy.context.temp_override(window=win, area=area, region=region):
        bpy.ops.ed.undo()
    yield
    assert labels() == before, labels()
    print("PASS viewport pick, cancel, apply and undo", flush=True)
    with bpy.context.temp_override(window=win, area=area, region=region):
        bpy.ops.object.mode_set(mode="OBJECT")
        bpy.context.active_object.hide_set(True)
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=20, y_subdivisions=20)
        bpy.context.active_object.data.polygons[0].hide = True
        bpy.ops.object.mode_set(mode="SCULPT")
    initial = labels()
    bpy.context.scene.sculpt_panel_sets.radius = 2
    invoke()
    yield
    key("W")
    key("LEFTMOUSE",point=(-.3,0,0))
    key("LEFTMOUSE","RELEASE",(-.3,0,0))
    yield
    key("LEFTMOUSE",point=(.3,0,0))
    key("LEFTMOUSE","RELEASE",(.3,0,0))
    key("LEFTMOUSE",point=(-.5,0,0))
    key("LEFTMOUSE","RELEASE",(-.5,0,0))
    yield
    key("B")
    key("LEFTMOUSE",point=(0,-.99,0))
    yield
    key("MOUSEMOVE","NOTHING",(0,.99,0))
    yield
    key("LEFTMOUSE","RELEASE",(0,.99,0))
    yield
    prior_mask = addon._active.blocked.copy()
    dab((0,0,0), ctrl=True)
    yield
    assert 0 < addon._active.blocked.sum() < prior_mask.sum()
    dab((0,0,0))
    yield
    key("B")
    key("SPACE")
    yield
    assert labels() == initial
    key("LEFTMOUSE",point=(.5,0,0))
    key("LEFTMOUSE","RELEASE",(.5,0,0))
    key("RET")
    yield
    clipped = labels()
    changed = sum(a != b for a,b in zip(initial, clipped))
    assert initial[0] == clipped[0] and .8*len(clipped) < changed < len(clipped), changed
    assert len(set(clipped)) == 3
    assert .5 < bpy.context.scene.sculpt_panel_sets.width < .7
    print("PASS viewport width sampling, mask barrier, hidden-face picking and queued Face Sets", flush=True)

    obj = bpy.context.view_layer.objects.active
    centers = addon.read(obj.data.polygons, "center", 3)
    ids = np.where(centers[:,0] < -.3, 10, np.where(centers[:,0] > .3, 20, 7)).astype(np.int32)
    with bpy.context.temp_override(window=win, area=area, region=region):
        addon.write_values(obj, ids)
        bpy.ops.ed.undo_push(message="Prepared three Face Sets for viewport test")
    settings = bpy.context.scene.sculpt_panel_sets
    settings.radius = 35
    invoke("EDIT")
    yield
    assert sidebar() == (["Merge Between Panels", "Clean Panel Islands", "Paint Area and Fill", "Cancel"], [])
    button("PAINT_AREA")
    yield
    assert addon._active.workflow == "FILL" and not addon._active.selected.any()
    assert settings.result == "ONE" and set(sidebar()[1]) == {"result", "radius", "wire"}
    dab((-.6,0,0), shift=True)
    yield
    dab((.6,0,0), shift=True)
    yield
    assert addon._active.protected == {10,20}
    key("LEFTMOUSE",point=(-.65,0,0))
    key("MOUSEMOVE","NOTHING",(.65,0,0))
    key("LEFTMOUSE","RELEASE",(.65,0,0))
    yield
    painted = addon._active.blocked.copy()
    assert painted.sum() > 20 and not addon._active.selected[ids != 7].any()
    settings.radius = 8
    dab((0,0,0), ctrl=True)
    yield
    assert 0 < addon._active.blocked.sum() < painted.sum()
    eligible = addon._active.selected.copy()
    assert eligible.any() and np.array_equal(labels(), ids)
    settings.result = "NORMALS"
    settings.threshold = .5
    assert abs(settings.threshold - .9) < 1e-6
    settings.threshold = .9876
    assert abs(settings.threshold - .9876) < 1e-6
    assert settings.bl_rna.properties["threshold"].precision == 4
    yield
    assert addon._active.normal_batch is not None
    assert "threshold" in sidebar()[1]
    settings.result = "ONE"
    yield
    assert addon._active.wire_batch is not None
    button("APPLY")
    yield
    filled = np.array(labels())
    assert np.array_equal(filled[~eligible], ids[~eligible])
    assert np.all(filled[eligible] == 21)
    with bpy.context.temp_override(window=win, area=area, region=region):
        bpy.ops.ed.undo()
    yield
    assert np.array_equal(labels(), ids)
    settings = bpy.context.scene.sculpt_panel_sets
    invoke("EDIT")
    yield
    dab((-.6,0,0))
    yield
    assert addon._active.target_id == 10
    assert set(sidebar()[1]) == {"radius", "wire"}
    initial_members = addon._active.selected.copy()
    button("GROW")
    yield
    assert addon._active.selected.sum() > initial_members.sum()
    button("SHRINK")
    yield
    settings.radius = 15
    dab((0,0,0))
    yield
    extended = addon._active.selected.copy()
    assert (extended & (ids == 7)).any()
    dab((0,0,0), ctrl=True)
    yield
    assert not np.array_equal(extended, addon._active.selected)
    dab((0,0,0))
    yield
    key("RET")
    yield
    assert (np.array(labels())[extended] == 10).all()
    assert np.array_equal(np.array(labels())[ids==20], ids[ids==20])
    print("PASS brush Ctrl erase, radius, wireframe, protected fill, live normals preview, undo, sampled ID edits and ring resizing", flush=True)
    with bpy.context.temp_override(window=win, area=area, region=region):
        assert bpy.ops.sculpt.panel_sets_pick("INVOKE_DEFAULT", initialize_normals=True) == {"RUNNING_MODAL"}
    yield
    assert addon._active.selected.sum() == len(ids)-1
    assert sidebar()[1] == ["threshold"]
    assert set(sidebar(expanded=True)[1]) == {"threshold", "radius", "wire"}
    settings.threshold = 1.1
    assert settings.threshold == 1
    yield
    assert len(np.unique(addon._active.normal_groups[addon._active.selected])) == len(ids)-1
    before_normals = np.array(labels())
    key("RET")
    yield
    applied = np.array(labels())
    assert sidebar() == home
    assert applied[0] == before_normals[0] and len(np.unique(applied[1:])) == len(ids)-1
    print("PASS full-visible initialization, threshold endpoint, normals commit", flush=True)

    # Three touching planar panels, separated by existing set borders.
    obj = bpy.context.view_layer.objects.active
    with bpy.context.temp_override(window=win, area=area, region=region):
        addon.write_values(obj, ids)
        bpy.ops.ed.undo_push(message="Prepared brush picking fixture")
    for workflow in ("PICK", "EDIT"):
        settings = bpy.context.scene.sculpt_panel_sets
        settings.radius = 2
        settings.respect = True
        invoke(workflow)
        yield
        if workflow == "EDIT":
            dab((-.6,0,0))
            yield
            button("REGION")
            yield
        op = addon._active
        key("LEFTMOUSE", point=(0,0,0))
        key("MOUSEMOVE", "NOTHING", (.7,0,0))
        key("LEFTMOUSE", "RELEASE", (.7,0,0))
        yield
        assert op.selected[ids==7].all() and op.selected[ids==20].all()
        assert not op.selected[0]
        dab((.7,0,0), ctrl=True)
        yield
        assert not op.selected[ids==20].any() and op.selected[ids==7].all()
        anchor = next(s for s, included in op.anchors.items() if included and ids[s]==7)
        key("B")
        dab(tuple(centers[anchor]))
        dab((0,.65,0))
        yield
        mask = op.blocked.copy()
        assert mask.sum() >= 2 and not op.selected[mask].any()
        assert mask[anchor] and op.selected[(ids==7) & ~mask].all()
        dab(tuple(centers[anchor]), ctrl=True)
        yield
        assert 0 < op.blocked.sum() < mask.sum() and op.selected[mask & ~op.blocked].all()
        button("FACE")
        yield
        dab((0,.65,0))
        dab((.7,0,0))
        yield
        assert not op.selected[op.blocked].any() and 0 < op.selected[ids==20].sum() < (ids==20).sum()
        key("R")
        dab((.7,0,0), shift=True)
        yield
        assert op.selected[ids==20].all() and not op.selected[op.blocked].any()
        final = op.selected.copy()
        assert np.array_equal(labels(), ids)
        key("RET")
        yield
        output = np.array(labels())
        assert (output[final] == (10 if workflow=="EDIT" else 21)).all()
        assert np.array_equal(output[~final], ids[~final])
        with bpy.context.temp_override(window=win, area=area, region=region):
            bpy.ops.ed.undo()
        yield
        assert np.array_equal(labels(), ids)
        print(f"PASS {workflow} region click/drag, Ctrl subtraction, mask/erase, brush switch, apply and undo", flush=True)

    with bpy.context.temp_override(window=win, area=area, region=region):
        bpy.ops.object.mode_set(mode="OBJECT")
        bpy.context.active_object.hide_set(True)
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=17, y_subdivisions=11)
        obj = bpy.context.active_object
        # A raised strip meets two flat panels. A pimple sits inside the left panel.
        for v in obj.data.vertices:
            x, y, _ = v.co
            if abs(x) < .07:
                v.co.z = .1 + .055 * (round((y+1)*5.5) % 2)
        peak = min(obj.data.vertices, key=lambda v: (v.co.x+.55)**2+v.co.y**2)
        peak.co.z = .14
        peak_point = tuple(peak.co)
        obj.data.update()
        bpy.ops.object.mode_set(mode="SCULPT")
        bpy.ops.ed.undo_push(message="Prepared norms cleanup sculpt")
        assert bpy.ops.sculpt.panel_sets_pick("INVOKE_DEFAULT", initialize_normals=True) == {"RUNNING_MODAL"}
    yield
    op = addon._active
    settings = bpy.context.scene.sculpt_panel_sets
    settings.threshold = .9999
    settings.radius = 18
    yield
    native = op.normal_groups.copy()
    original = labels()
    previous = native
    assert "Merge Between Panels" in sidebar()[0] and "Clean Panel Islands" in sidebar()[0]
    for kind, prop, center in (("MERGE", "merge_size", (0,0,.1)), ("CLEAN", "island_size", peak_point)):
        button(kind)
        yield
        assert prop in sidebar()[1] and not op.cleanup_mask.any()
        dab(center)
        yield
        assert op.cleanup_mask.any() and np.array_equal(op.normal_groups[~op.cleanup_mask], previous[~op.cleanup_mask])
        dab(center, ctrl=True)
        yield
        assert not op.cleanup_mask.any() and np.array_equal(op.normal_groups, previous)
        setattr(settings, prop, 0)
        button("ALL")
        yield
        assert np.array_equal(op.normal_groups, previous)
        setattr(settings, prop, 15)
        yield
        assert op.cleanup_changed > 0, (kind, np.unique(previous, return_counts=True))
        after = op.normal_groups.copy()
        button("APPLY")
        yield
        assert op.cleanup_tool is None and np.array_equal(op.normal_groups, after) and labels() == original
        previous = after
    button("CLEAN")
    yield
    key("ESC")
    yield
    assert len(op.cleanup_passes) == 2 and np.array_equal(op.normal_groups, previous)
    settings.threshold = .9998
    yield
    settings.threshold = .9999
    yield
    assert np.array_equal(op.normal_groups, previous)
    key("RET")
    yield
    committed = np.array(labels())
    assert len(np.unique(committed)) == len(np.unique(previous)) < len(np.unique(native))
    expected = max(1, max(original)) + 1 + np.searchsorted(np.unique(native), previous)
    assert np.array_equal(committed, expected), "Unaffected panel IDs shifted after cleaning"
    with bpy.context.temp_override(window=win, area=area, region=region):
        bpy.ops.ed.undo()
    yield
    assert labels() == original
    print("PASS both masked cleanup buttons, live thresholds, pass staging/discard, replay, Apply and Undo", flush=True)

    # Arbitrary existing IDs distinguish editing the mesh from reinitializing it.
    stored = (native * 13 + 57).astype(np.int32)
    with bpy.context.temp_override(window=win, area=area, region=region):
        bpy.context.scene.sculpt_panel_sets.merge_size = 15
        bpy.context.scene.sculpt_panel_sets.island_size = 15
        addon.write_values(bpy.context.active_object, stored)
        bpy.ops.ed.undo_push(message="Existing Face Sets with sparse IDs")
    for kind in ("MERGE", "CLEAN"):
        invoke("EDIT")
        yield
        button(kind)
        yield
        op = addon._active
        assert "Apply Cleanup" in sidebar()[0] and op.target_id is None
        assert np.array_equal(op.normal_groups, stored) and not op.cleanup_mask.any()
        button("ALL")
        yield
        key("ESC")
        yield
        assert op.workflow == "EDIT" and np.array_equal(labels(), stored)
        button(kind)
        yield
        button("ALL")
        yield
        dab((.6,.3,0), ctrl=True)
        yield
        mask = op.cleanup_mask.copy()
        expected = op.normal_groups.copy()
        assert not mask.all() and np.array_equal(expected[~mask], stored[~mask])
        assert np.any(expected != stored) and np.array_equal(labels(), stored)
        button("APPLY")
        yield
        assert sidebar() == home and np.array_equal(labels(), expected)
        with bpy.context.temp_override(window=win, area=area, region=region):
            bpy.ops.ed.undo()
        yield
        assert np.array_equal(labels(), stored)
    print("PASS existing-set merge and island cleanup, Back, masked Apply, exact IDs and Undo", flush=True)


steps = run()
def tick():
    try:
        next(steps)
        return .35
    except StopIteration:
        bpy.ops.wm.quit_blender()
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)

bpy.app.timers.register(tick, first_interval=2)

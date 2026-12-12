"""Run with Blender --background --python install.py to install for the current user."""

import shutil
from pathlib import Path

import addon_utils
import bpy

project = Path(__file__).resolve().parents[1]
engine = project / "build" / "B-remesh.exe"
for binary in (engine, engine.with_name("BRemeshField.dll"), engine.with_name("BRemeshGuided.exe")):
    if not binary.is_file():
        raise FileNotFoundError(binary)

name = "feature_remesh"
source = project / "blender" / name
addons = Path(bpy.utils.user_resource("SCRIPTS", path="addons", create=True))
destination = addons / name
destination.mkdir(exist_ok=True)
if addon_utils.check(name)[1]:
    addon_utils.disable(name, default_set=False)
for filename in (
    "__init__.py",
    "bridge.py",
    "border_preview.py",
    "cage_cache.py",
    "bands.py",
    "caps.py",
    "charts.py",
    "transfer.py",
    "regions.py",
    "face_set_loops.py",
    "mirror_picker.py",
    "mirror_rows.py",
    "panel_curves.py",
    "patch_layout.py",
    "surface_worker.py",
    "surface.py",
    "guided.py",
    "detail.py",
    "diagnostics.py",
    "seam_repair.py",
    "contours.py",
    "panels.py",
    "poles.py",
    "tracking.py",
    "planner.py",
    "marked.py",
    "symmetry.py",
    "redirection.py",
    "progress.py",
    "remesh_worker.py",
):
    shutil.copy2(source / filename, destination / filename)
shutil.copy2(project / "README.txt", destination / "README.txt")
(destination / "engine_path.txt").write_text(str(engine), encoding="utf-8")
bpy.utils.refresh_script_paths()
if addon_utils.enable(name, default_set=True) is None:
    raise RuntimeError("Blender could not enable B-remesh")
if "FINISHED" not in bpy.ops.wm.save_userpref():
    raise RuntimeError("Blender could not save the enabled add-on")
print(f"Installed B-remesh at {destination}")

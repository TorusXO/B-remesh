"""Run the regular Blender operator in an isolated process and publish its stages."""

import json
import os
import signal
import subprocess
import sys
from array import array
from pathlib import Path

import bpy


class RemeshJob:
    def __init__(self, folder):
        self.folder = folder
        self.process = None
        self.log = None
        self.offset = 0
        self.fraction = 0.02
        self.label = "Opening solver"

    def start(self, operator, engine):
        surface = operator.surface
        bpy.data.libraries.write(
            str(self.folder / "input.blend"), {surface}, path_remap="ABSOLUTE"
        )
        config = {
            "mesh": surface.name,
            "cage_cache": str(Path(bpy.app.tempdir) / "b-remesh-cages") if bpy.app.tempdir else None,
            "settings": {
                key: value
                for key, value in vars(operator.job_settings).items()
                if key not in {"cap_matrix", "flow_lines", "mirror_side", "mirror"}
            },
            "flow_lines": getattr(operator.job_settings, "flow_lines", []),
            "mirror_direction": operator.mirror_direction,
            "matrix": [list(row) for row in operator.source.matrix_world],
            "target": operator.target,
            "engine": engine,
        }
        (self.folder / "job.json").write_text(json.dumps(config), encoding="utf-8")
        self.log = (self.folder / "worker.log").open("wb")
        self.process = subprocess.Popen(
            [
                bpy.app.binary_path,
                "--background",
                "--factory-startup",
                "--threads",
                "4",
                "--python-exit-code",
                "1",
                "--python",
                str(Path(__file__).resolve()),
                "--",
                str(self.folder),
            ],
            stdout=self.log,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            start_new_session=os.name != "nt",
        )

    def read_progress(self):
        path = self.folder / "progress.jsonl"
        if not path.exists():
            return False
        previous = self.offset
        with path.open("rb") as stream:
            stream.seek(self.offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                self.fraction, self.label = json.loads(line)
                self.offset += len(line)
        return self.offset != previous

    def result(self, surface):
        if self.process.returncode:
            error = self.folder / "error.txt"
            if error.is_file():
                raise ValueError(error.read_text(encoding="utf-8").strip())
            raise ValueError(
                f"B-remesh worker stopped (exit {self.process.returncode})"
            )
        info = json.loads((self.folder / "result.json").read_text(encoding="utf-8"))
        if info["reuse"]:
            return surface, info["reference"]
        with bpy.data.libraries.load(str(self.folder / "result.blend")) as (
            available,
            loaded,
        ):
            loaded.meshes = [info["mesh"]]
        mesh = loaded.meshes[0]
        try:
            for material in surface.materials:
                mesh.materials.append(material)
        except Exception:
            bpy.data.meshes.remove(mesh)
            raise
        return mesh, info["reference"]

    def close(self):
        if self.process and self.process.poll() is None:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/PID", str(self.process.pid), "/T", "/F"],
                    capture_output=True,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
            else:
                os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait()
        if self.log:
            self.log.close()


def solve(folder):
    import addon_utils
    from mathutils import Matrix

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    config = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    os.environ["FEATURE_REMESH_ENGINE"] = config["engine"]
    os.environ["BREMESH_PROGRESS_LOG"] = str(folder / "progress.jsonl")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    addon = addon_utils.enable(Path(__file__).parent.name)
    with bpy.data.libraries.load(str(folder / "input.blend")) as (_, loaded):
        loaded.meshes = [config["mesh"]]
    surface = loaded.meshes[0]
    obj = bpy.data.objects.new("B-remesh input", surface)
    bpy.context.collection.objects.link(obj)
    obj.matrix_world = Matrix(config["matrix"])
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    settings = bpy.context.scene.feature_remesh_settings
    for name, value in config["settings"].items():
        setattr(settings, name, value)
    settings.hide_input = True
    bpy.context.scene.feature_remesh_target = config["target"]
    # A parent transform can contribute shear that a standalone object cannot store.
    addon.progress.world_basis = Matrix(config["matrix"]).to_3x3()
    addon.progress.cage_cache = config.get("cage_cache")
    addon.progress.flow_lines = config.get("flow_lines", [])
    with (folder / "progress.jsonl").open("a", encoding="utf-8", buffering=1) as stream:

        def progress(fraction, label):
            print(json.dumps([fraction, label]), file=stream, flush=True)

        addon.progress.receiver = progress
        progress(0.05, "Reading input mesh")
        if bpy.ops.object.feature_remesh(mirror_direction=config.get("mirror_direction", 0)) != {"FINISHED"}:
            raise ValueError("The solver cancelled the remesh")
        progress(0.98, "Returning mesh to Blender")
        mesh = obj.data
        info = {
            "mesh": mesh.name,
            "reference": obj.feature_remesh_surface is not None,
            "reuse": mesh == surface,
        }
        if not info["reuse"]:
            indices = array("i", [0]) * len(mesh.polygons)
            mesh.polygons.foreach_get("material_index", indices)
            mesh.materials.clear()
            mesh.polygons.foreach_set("material_index", indices)
            bpy.data.libraries.write(str(folder / "result.blend"), {mesh})
        (folder / "result.json").write_text(json.dumps(info), encoding="utf-8")


if __name__ == "__main__":
    directory = Path(sys.argv[sys.argv.index("--") + 1])
    try:
        solve(directory)
    except Exception as exc:
        (directory / "error.txt").write_text(str(exc), encoding="utf-8")
        raise

"""Reuse evaluated Decimate meshes within one Blender session."""

import hashlib
import os
from pathlib import Path
from uuid import uuid4

import bpy
import numpy as np


def _update(digest, array):
    data = np.ascontiguousarray(array)
    digest.update(str((data.dtype.str, data.shape)).encode("ascii"))
    if data.size:
        digest.update(memoryview(data).cast("B"))


class CageCache:
    def __init__(self, root, xyz, triangles, parents, marks):
        self.root = Path(root)
        # Cache only the inputs to manifold_proxy. UVs and paint are sampled
        # later. A changed panel constraint still produces different pin IDs.
        self.source = hashlib.blake2b(digest_size=24)
        self.source.update(b"panel-decimate-v1" + bpy.app.build_hash)
        for array in (xyz, triangles, parents):
            _update(self.source, array)
        if marks is not None:
            self.source.update(b"marked")
            _update(self.source, marks.pairs)
            _update(self.source, marks.labels)

    def path(self, budget, pins):
        digest = self.source.copy()
        digest.update(str(int(budget)).encode("ascii"))
        _update(digest, pins)
        return self.root / (digest.hexdigest() + ".blend")

    def load(self, path):
        if path.is_file():
            try:
                with bpy.data.libraries.load(str(path)) as (available, loaded):
                    if len(available.meshes) != 1:
                        return None
                    loaded.meshes = available.meshes
                mesh = loaded.meshes[0]
            except (OSError, RuntimeError):
                return None
            if mesh is not None:
                try:
                    os.utime(path, None)
                except OSError:
                    pass
                return mesh
        return None

    def store(self, path, mesh):
        # Never publish a partial mesh if a worker is cancelled mid-write.
        pending = path.with_name(uuid4().hex + ".part")
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            bpy.data.libraries.write(str(pending), {mesh})
            os.replace(pending, path)
            entries = sorted(self.root.glob("*.blend"), key=lambda p: p.stat().st_mtime_ns,
                             reverse=True)
            size = 0
            for index, entry in enumerate(entries):
                size += entry.stat().st_size
                if index >= 16 or size > 256 * 1024**2:
                    entry.unlink(missing_ok=True)
        except (OSError, RuntimeError):
            pass
        finally:
            try:
                pending.unlink(missing_ok=True)
            except OSError:
                pass


class PanelReducer:
    """Decimate one immutable panel input with different budgets and pins."""

    def __init__(self, xyz, triangles, parents, marks, root):
        self.xyz, self.triangles, self.parents, self.marks = xyz, triangles, parents, marks
        self.cache = (CageCache(root, xyz, triangles, parents, marks)
                      if root and len(triangles) >= 100000 else None)

    def reduce(self, budget, pins):
        from .surface import manifold_proxy

        if self.cache:
            path = self.cache.path(budget, pins)
            mesh = self.cache.load(path)
            if mesh is not None:
                print(f"B-remesh reused a decimated panel cage ({len(mesh.polygons):,} triangles)", flush=True)
                return mesh
        mesh, _ = manifold_proxy(self.xyz, self.triangles, budget, self.marks,
                                 pins=pins, triangle_parents=self.parents)
        if self.cache:
            self.cache.store(path, mesh)
        return mesh

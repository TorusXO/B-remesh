"""Run against the built Qt executable. Only writes outputs in a temporary directory."""
import ctypes
import math
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parent
exe = root / "build" / "B-remesh.exe"
square = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
triangles = "f 1 2 3\nf 1 3 4\n"


def verify_direction_field():
    # Analytic fixtures for the recovered interior-edge equations. The
    # transport signs, fixed-face terms and half-turn ties are observable here.
    solve = ctypes.CDLL(str(exe.with_name("BRemeshField.dll"))).bremesh_solve_field
    solve.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                      ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_ubyte),
                      ctypes.POINTER(ctypes.c_double)]
    solve.restype = ctypes.c_int
    def check(initial, edges, transport, fixed, expected):
        endpoints = [vertex for pair in edges for vertex in pair]
        angles = (ctypes.c_double * len(initial))(*initial)
        result = solve(len(initial), len(edges), (ctypes.c_int * len(endpoints))(*endpoints),
                       (ctypes.c_double * len(transport))(*transport),
                       (ctypes.c_ubyte * len(fixed))(*fixed), angles)
        assert result == 0 and all(math.isclose(x, y, abs_tol=1e-7)
                                   for x,y in zip(angles, expected)), list(angles)

    check([0,0,0.4], [(0,1),(1,2)], [0.2,0.1], [1,0,1], [0,0.15,0.4])
    quarter = 1.5707963705062866
    for sign in (-1,1):
        check([0,sign*quarter/2], [(0,1)], [0], [1,0], [0,sign*quarter])
    check([0,0.1,0.7,0.9], [(0,1),(2,3)], [0,0], [0,0,0,0], [0,0,0.7,0.7])
    print("Native direction field verified on transported, pinned and disconnected faces.")


verify_direction_field()


def verify_quad_coarsening():
    coarsen = ctypes.CDLL(str(exe.with_name("BRemeshField.dll"))).bremesh_coarsen_quads
    coarsen.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    # Shuffle faces and rotate their corners so no index order identifies the parent.
    faces = [(8, 7, 4, 5), (3, 0, 1, 4), (3, 4, 7, 6), (1, 2, 5, 4)]
    verts = (ctypes.c_int * 16)(*(v for face in faces for v in face))
    edges = {}
    ids = []
    for face in faces:
        for a, b in zip(face, face[1:] + face[:1]):
            ids.append(edges.setdefault(tuple(sorted((a, b))), len(edges)))
    ids = (ctypes.c_int * 16)(*ids)
    xyz = (ctypes.c_float * 27)(*(c for y in range(3) for x in range(3) for c in (x, y, 0)))
    parent = (ctypes.c_int * 4)()
    def run():
        return coarsen(xyz, 9, verts, ids, len(edges), 4, parent)
    assert run() == 1
    ring = list(parent)
    index = ring.index(0)
    assert ring[index:] + ring[:index] == [0, 2, 8, 6]
    xyz[3 * 4 + 2] = .5
    assert run() == 0, "A raised center must survive coarsening"
    xyz[3 * 4 + 2] = 0
    xyz[3 * 1 + 2] = .5
    assert run() == 0, "A bent open border must survive coarsening"


verify_quad_coarsening()


def faces(obj):
    return [[int(corner.split("/")[0]) for corner in row.split()[1:]]
            for row in obj.splitlines() if row.startswith("f ")]


def edges(obj):
    return {tuple(sorted((a,b))) for ring in faces(obj)
            for a,b in zip(ring,ring[1:]+ring[:1])}


with tempfile.TemporaryDirectory() as directory:
    directory = Path(directory)
    source = directory / "in.obj"
    output = directory / "out.obj"

    def run(obj, target=1):
        source.write_text(obj)
        subprocess.run([exe,"--remesh",source,output,str(target)],check=True,timeout=20)
        return output.read_text()

    assert len(faces(run(square + triangles))) == 1
    assert len(faces(run(square + triangles,2))) == 2
    dense = run(square + "f 1 2 3 4\n", 100)
    coarse = run(dense, 25)
    assert len(faces(coarse)) == 25 and all(len(f) == 4 for f in faces(coarse))
    assert sum(row.startswith("v ") for row in coarse.splitlines()) == 36
    assert len(faces(run(square + "f -4 -3 -2\nf -4 -2 -1\n"))) == 1
    folded = run("v 0 0 0\nv 2 0 0\nv .3 .3 0\nv 0 2 0\nf 1 2 3 4\n", 100)
    xy = [tuple(map(float, row.split()[1:3])) for row in folded.splitlines() if row.startswith("v ")]
    for quad in faces(folded):
        assert len(quad) == 4
        for i in range(4):
            a, b, c = (xy[quad[j % 4] - 1] for j in (i, i + 1, i + 2))
            assert (b[0]-a[0])*(c[1]-b[1]) - (b[1]-a[1])*(c[0]-b[0]) > 0
    islands = []
    for i in range(100):
        corners = [(0, 0), (1, 0), (1, 1), (0, 1)][:3 if i == 99 else 4]
        islands.extend(f"v {2*i+x} {y} 0" for x, y in corners)
        islands.append("f " + " ".join(str(4*i+j+1) for j in range(len(corners))))
    mixed = faces(run("\n".join(islands) + "\n", 101))
    assert len(mixed) == 102 and all(len(f) == 4 for f in mixed)
    print("Concave corner orientation and independent component budgets verified.")
    for constrained in [
        square + "# crease 1 3\n" + triangles,
        square + "l 1 2 3 1\n" + triangles,
        square + "usemtl A\nf 1 2 3\nusemtl B\nf 1 3 4\n",
        square.replace("v 0 1 0","v 0 1 0.25") + triangles,
        square + "vt 0 0\nvt 1 1\nf 1/1 2/1 3/1\nf 1/2 3/1 4/1\n",
        square + "vn 0 0 1\nvn 0 1 0\nf 1//1 2//1 3//1\nf 1//2 3//1 4//1\n",
    ]:
        result = run(constrained)
        assert len(faces(result)) == 2 and (1,3) in edges(result)

    source.write_text(square + "l 2 4\n" + triangles)
    previous = output.read_bytes()
    error = subprocess.run([exe,"--remesh",source,output,"1"],capture_output=True,timeout=20)
    assert error.returncode != 0 and output.read_bytes() == previous

    sample = (root/"beveled-housing.obj").read_text()
    result = run(sample,32)
    for start in (1,9,17,25):
        assert all(tuple(sorted((start+i,start+(i+1)%8))) in edges(result) for i in range(8))
    assert [row for row in sample.splitlines() if row.startswith("v ")] == [
        row for row in result.splitlines() if row.startswith("v ")]
    assert len(faces(result)) < 64
    print(f"Beveled housing: {len(faces(sample))} input, {len(faces(result))} output. Four perimeter loops preserved.")
    subprocess.run([exe,"--smoke-test"],timeout=10,check=True,creationflags=subprocess.CREATE_NO_WINDOW)

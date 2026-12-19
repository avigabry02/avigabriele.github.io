"""Make a light web copy of Unitree's Go2-W MuJoCo model (BSD-3).

Reads the original meshes, decimates them, writes binary STL, and writes
go2w_web.xml that points at the STLs. Wheel collision becomes a sphere.
"""
import re, struct, sys
from pathlib import Path
import numpy as np
import fast_simplification

SRC = Path(sys.argv[1])          # folder with go2w.xml and assets/
OUT = Path(sys.argv[2])          # site sim folder
KEEP = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1
(OUT / "meshes").mkdir(parents=True, exist_ok=True)


def read_obj(p):
    V, F = [], []
    for line in p.read_text(errors="ignore").splitlines():
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            idx = [int(t.split("/")[0]) for t in line.split()[1:]]
            idx = [i - 1 if i > 0 else len(V) + i for i in idx]
            for k in range(1, len(idx) - 1):
                F.append([idx[0], idx[k], idx[k + 1]])
    return np.array(V, float), np.array(F, int)


def read_stl(p):
    b = p.read_bytes()
    if b[:5].lower() == b"solid" and b"facet" in b[:400]:
        pts = re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", b)
        tri = np.array(pts, float).reshape(-1, 3, 3)
    else:
        n = struct.unpack("<I", b[80:84])[0]
        rec = np.frombuffer(b[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
        tri = rec["v"].astype(float)
    V, inv = np.unique(tri.reshape(-1, 3).round(7), axis=0, return_inverse=True)
    return V, inv.reshape(-1, 3)


def write_stl(p, V, F):
    tri = V[F].astype(np.float32)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    rec = np.zeros(len(F), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["n"], rec["v"] = n, tri
    with open(p, "wb") as f:
        f.write(b"go2w web mesh".ljust(80, b" "))
        f.write(struct.pack("<I", len(F)))
        f.write(rec.tobytes())


xml = (SRC / "go2w.xml").read_text()
total_in = total_out = 0
for fname in sorted(set(re.findall(r'<mesh file="([^"]+)"', xml))):
    p = SRC / "assets" / fname
    V, F = read_obj(p) if fname.endswith(".obj") else read_stl(p)
    keep = KEEP if len(F) > 3000 else 0.5
    if fname == "wheel.stl":
        keep = 0.15
    if fname.startswith("base_"):
        keep = 0.3          # overlapping body shells: keep them close to the original
    if len(F) > 800:
        V2, F2 = fast_simplification.simplify(V.astype(np.float32), F.astype(np.int32), target_reduction=1 - keep)
    else:
        V2, F2 = V, F
    stem = Path(fname).stem
    write_stl(OUT / "meshes" / f"{stem}.stl", np.asarray(V2), np.asarray(F2))
    total_in += len(F); total_out += len(F2)
    if stem == "wheel":
        ext = V.max(0) - V.min(0)
        print("wheel extents", ext.round(4))
    xml = xml.replace(f'<mesh file="{fname}"', f'<mesh name="{stem}" file="{stem}.stl"')
print("faces", total_in, "->", total_out)

xml = xml.replace('meshdir="assets"', 'meshdir="meshes"')
# Wheel collision: sphere instead of the mesh hull, low rolling friction
# (a 0.01 m rolling coefficient makes the wheels hop and slip in MuJoCo).
xml, n = re.subn(r'<geom[^>]*mesh="wheel" class="foot"\s*/>',
                 '<geom type="sphere" pos="0 0 0" size="0.086" class="foot" friction="0.9 0.005 0.0005" />', xml)
assert n == 4, n
# the wheel's visual mesh must not collide (it would add a frictionless contact)
xml, n = re.subn(r'<geom type="mesh" rgba="0.15 0.15 0.15 1" mesh="wheel"', '<geom type="mesh" rgba="0.15 0.15 0.15 1" mesh="wheel" contype="0" conaffinity="0" group="2"', xml)
assert n == 4, n
(OUT / "go2w_web.xml").write_text(xml)

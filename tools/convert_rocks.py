#!/usr/bin/env python3
"""Convert the 'Rock 17' free rock pack (OBJ + 4K PBR textures) into assets/rocks/:
rocks.bin (4 LODs generated here) and the textures.

usage: tools/convert_rocks.py <pack directory>

The pack ships one 125k-triangle mesh and no LODs, so LODs are built by vertex
clustering: vertices are merged per grid cell *and* per UV cell, so UV seams are
never welded (no texture tearing), triangles that collapse are dropped.

rocks.bin (little endian):
  b"ROCK" u32 version=1, f32 height (m), u32 lod_count
  per LOD: u32 vertex_count, u32 index_count,
     vertices: f32 pos[3], f32 normal[3], f32 uv[2]   (32 bytes)
     indices: u32
"""
import math, os, struct, sys, zipfile, shutil

pack = os.path.expanduser(sys.argv[1])
here = os.path.dirname(os.path.abspath(__file__))
out_dir = os.path.join(here, '..', 'assets', 'rocks')
os.makedirs(os.path.join(out_dir, 'textures'), exist_ok=True)

src = os.path.join(pack, 'source')
zpath = os.path.join(src, next(f for f in os.listdir(src) if f.endswith('.zip')))
with zipfile.ZipFile(zpath) as z:
    name = next(n for n in z.namelist() if n.endswith('.obj'))
    obj = z.read(name).decode('utf-8', 'replace').splitlines()

P, T, N, faces = [], [], [], []
for line in obj:
    if line.startswith('v '):
        P.append(tuple(map(float, line.split()[1:4])))
    elif line.startswith('vt '):
        T.append(tuple(map(float, line.split()[1:3])))
    elif line.startswith('vn '):
        N.append(tuple(map(float, line.split()[1:4])))
    elif line.startswith('f '):
        corners = []
        for c in line.split()[1:]:
            parts = (c.split('/') + ['', ''])[:3]
            corners.append(tuple(int(x) - 1 if x else -1 for x in parts))
        for k in range(1, len(corners) - 1):
            faces.append((corners[0], corners[k], corners[k + 1]))

# Unique vertices (Blender OBJ: Y-up, metres; flip v for a top-left texture origin).
uniq, verts = {}, []
tris = []
for f in faces:
    ids = []
    for (pi, ti, ni) in f:
        key = (pi, ti, ni)
        if key not in uniq:
            uniq[key] = len(verts)
            p = P[pi]
            n = N[ni] if ni >= 0 else (0.0, 1.0, 0.0)
            t = T[ti] if ti >= 0 else (0.0, 0.0)
            verts.append((p[0], p[1], p[2], n[0], n[1], n[2], t[0], 1.0 - t[1]))
        ids.append(uniq[key])
    tris.append(tuple(ids))

ys = [v[1] for v in verts]
height = max(ys) - min(ys)

def cluster(cell):
    if cell <= 0:
        return verts, [i for t in tris for i in t]
    uvc = cell * 1.5
    # Positions are averaged per spatial cell only, so both sides of a UV seam land on
    # the same point (no crack); UVs and normals are averaged per (cell, UV cell).
    pos_acc = {}
    for v in verts:
        k = (math.floor(v[0] / cell), math.floor(v[1] / cell), math.floor(v[2] / cell))
        a = pos_acc.setdefault(k, [0, 0.0, 0.0, 0.0])
        a[0] += 1
        a[1] += v[0]; a[2] += v[1]; a[3] += v[2]
    acc, remap = {}, []
    for v in verts:
        key = (math.floor(v[0] / cell), math.floor(v[1] / cell), math.floor(v[2] / cell),
               math.floor(v[6] / uvc), math.floor(v[7] / uvc))
        a = acc.setdefault(key, [len(acc), 0, [0.0] * 8])
        a[1] += 1
        for k in range(8):
            a[2][k] += v[k]
        remap.append(a[0])
    out = [None] * len(acc)
    for key, (idx, cnt, s) in acc.items():
        pa = pos_acc[key[:3]]
        n = [s[3] / cnt, s[4] / cnt, s[5] / cnt]
        l = math.sqrt(sum(c * c for c in n)) or 1.0
        out[idx] = (pa[1] / pa[0], pa[2] / pa[0], pa[3] / pa[0], n[0] / l, n[1] / l, n[2] / l, s[6] / cnt, s[7] / cnt)
    seen, idx = set(), []
    for t in tris:
        a, b, c = remap[t[0]], remap[t[1]], remap[t[2]]
        if a == b or b == c or a == c:
            continue
        k = tuple(sorted((a, b, c)))
        if k in seen:
            continue
        seen.add(k)
        idx += [a, b, c]
    # Drop vertices no longer referenced.
    used = sorted(set(idx))
    pos = {o: i for i, o in enumerate(used)}
    return [out[o] for o in used], [pos[i] for i in idx]

cells = [0.0, 0.02, 0.05, 0.12]  # metres, for the 70 cm source rock
blob = bytearray(b'ROCK' + struct.pack('<IfI', 1, height, len(cells)))
for c in cells:
    vs, ix = cluster(c)
    print(f'LOD cell {c * 100:4.0f} cm: {len(ix) // 3:7d} tris, {len(vs):6d} verts')
    blob += struct.pack('<II', len(vs), len(ix))
    for v in vs:
        blob += struct.pack('<8f', *v)
    blob += struct.pack(f'<{len(ix)}I', *ix)
open(os.path.join(out_dir, 'rocks.bin'), 'wb').write(blob)

tex = os.path.join(pack, 'textures')
for f in os.listdir(tex):
    low = f.lower()
    for kind in ('basecolor', 'normal', 'roughness'):
        if kind in low and 'internal' not in low:
            shutil.copy(os.path.join(tex, f), os.path.join(out_dir, 'textures', f'rock_{kind}{os.path.splitext(f)[1]}'))
print(f'height {height:.2f} m, wrote {len(blob) / 1e6:.1f} MB rocks.bin')

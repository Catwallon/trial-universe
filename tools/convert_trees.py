#!/usr/bin/env python3
"""Convert the 'pine trees pack (lowpoly, game ready, LODs)' FBX + textures into
assets/trees/: trees.bin (meshes) and the PNG textures the renderer needs.

usage: tools/convert_trees.py <pack directory>

trees.bin (little endian):
  b"TREE" u32 version=1, u32 species
  per species: u8 name_len, name, f32 height, f32 radius, 4 LODs (0, 1, 2, billboard):
     u32 vertex_count, u32 index_count,
     vertices: f32 pos[3], f32 normal[3], f32 uv[2], u8 material, u8 ao, u16 pad (36 bytes)
     indices: u32
  material: 0 bark, 1 needle clusters, 2 billboard (texture layer = species)
"""
import os, struct, sys, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fbx

pack = os.path.expanduser(sys.argv[1])
out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets', 'trees')
os.makedirs(out_dir, exist_ok=True)

ver, top = fbx.parse(os.path.join(pack, 'source', 'Pine_pack.fbx'))
objs = next(n for n in top if n[0] == 'Objects')[2]
conns = [c[1] for c in next(n for n in top if n[0] == 'Connections')[2]]
byid = {o[1][0]: o for o in objs}
name = {o[1][0]: o[1][1].split('\x00')[0] for o in objs}
kind = {o[1][0]: o[0] for o in objs}

def children(pid, k):
    return [c[1] for c in conns if c[2] == pid and kind.get(c[1]) == k]

def sub(node, key):
    return next((c for c in node[2] if c[0] == key), None)

def layer(geom, elem, values, index):
    e = sub(geom, elem)
    if e is None:
        return None
    vals = sub(e, values)[1][0]
    mapping = sub(e, 'MappingInformationType')[1][0]
    ref = sub(e, 'ReferenceInformationType')[1][0]
    idx = sub(e, index)[1][0] if ref == 'IndexToDirect' else None
    return vals, mapping, idx

def mesh(model_id, billboard):
    geom = byid[children(model_id, 'Geometry')[0]]
    mats = [name[m] for m in children(model_id, 'Material')]
    P = sub(geom, 'Vertices')[1][0]
    poly = sub(geom, 'PolygonVertexIndex')[1][0]
    N = layer(geom, 'LayerElementNormal', 'Normals', 'NormalsIndex')
    U = layer(geom, 'LayerElementUV', 'UV', 'UVIndex')
    C = layer(geom, 'LayerElementColor', 'Colors', 'ColorIndex')
    M = sub(sub(geom, 'LayerElementMaterial'), 'Materials')[1][0] if sub(geom, 'LayerElementMaterial') else None

    def get(L, comps, pv, cp):
        if L is None:
            return None
        vals, mapping, idx = L
        i = pv if mapping == 'ByPolygonVertex' else cp
        if idx is not None:
            i = idx[i]
        return tuple(vals[i * comps:(i + 1) * comps])

    verts, index_of, tris = [], {}, []
    corners, poly_i = [], 0
    for pv, raw in enumerate(poly):
        cp = raw if raw >= 0 else ~raw
        corners.append((pv, cp))
        if raw < 0:
            mid = M[poly_i] if M and len(M) > 1 else (M[0] if M else 0)
            mname = mats[mid] if mid < len(mats) else ''
            mat = 2 if billboard else (0 if 'Bark' in mname else 1)
            ids = []
            for pv2, cp2 in corners:
                x, y, z = P[cp2 * 3:cp2 * 3 + 3]
                n = get(N, 3, pv2, cp2) or (0.0, 0.0, 1.0)
                uv = get(U, 2, pv2, cp2) or (0.0, 0.0)
                col = get(C, 4, pv2, cp2)
                ao = int(round(max(0.0, min(1.0, col[0] if col else 1.0)) * 255))
                # Blender Z-up -> Y-up (the FBX root rotates -90° about X), metres.
                v = (x, z, -y, n[0], n[2], -n[1], uv[0], 1.0 - uv[1], mat, ao)
                if v not in index_of:
                    index_of[v] = len(verts)
                    verts.append(v)
                ids.append(index_of[v])
            for k in range(1, len(ids) - 1):
                tris += [ids[0], ids[k], ids[k + 1]]
            corners, poly_i = [], poly_i + 1
    return verts, tris

roots = sorted((i for i in byid if kind[i] == 'Model' and name[i].startswith('Pine_') and
                not any(t in name[i] for t in ('_LOD', '_Billboard'))), key=lambda i: name[i])
blob = bytearray(b'TREE' + struct.pack('<II', 1, len(roots)))
for sp, rid in enumerate(roots):
    kids = {name[c]: c for c in children(rid, 'Model')}
    sname = name[rid]
    lods = [mesh(kids[f'{sname}_LOD{l}'], False) for l in range(3)] + [mesh(kids[f'{sname}_Billboard_LOD3'], True)]
    xs = [v for v in lods[0][0]]
    height = max(v[1] for v in xs) - min(v[1] for v in xs)
    radius = max((v[0] ** 2 + v[2] ** 2) ** 0.5 for v in xs)
    ao = [v[9] for v in xs]
    print(f'{sname:16s} height {height:5.1f} m  radius {radius:4.1f} m  ' +
          '  '.join(f'LOD{l} {len(t) // 3:6d} tris' for l, (_, t) in enumerate(lods)) +
          f'  ao {min(ao)}..{max(ao)}')
    blob += struct.pack('<B', len(sname)) + sname.encode() + struct.pack('<ff', height, radius)
    for l, (vs, ts) in enumerate(lods):
        blob += struct.pack('<II', len(vs), len(ts))
        for v in vs:
            mat = v[8] if v[8] < 2 else 2
            blob += struct.pack('<8fBBH', *v[:8], mat, v[9], 0)
        blob += struct.pack(f'<{len(ts)}I', *ts)
open(os.path.join(out_dir, 'trees.bin'), 'wb').write(blob)

tex = os.path.join(pack, 'textures')
os.makedirs(os.path.join(out_dir, 'textures'), exist_ok=True)
for f in os.listdir(tex):
    if f.startswith(('Bark_', 'Cluster_full_')) or '_Billboard_' in f:
        shutil.copy(os.path.join(tex, f), os.path.join(out_dir, 'textures', f))
print(f'wrote {len(blob) / 1e6:.1f} MB trees.bin, species: {[name[r] for r in roots]}')

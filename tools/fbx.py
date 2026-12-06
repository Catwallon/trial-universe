"""Minimal binary FBX (7.x) reader: node tree with typed properties (arrays inflated)."""
import struct, zlib, sys
def parse(path):
    data = open(path, 'rb').read()
    assert data[:20] == b'Kaydara FBX Binary  '
    ver = struct.unpack_from('<I', data, 23)[0]
    wide = ver >= 7500
    def prop(o):
        t = chr(data[o]); o += 1
        if t == 'Y': return struct.unpack_from('<h', data, o)[0], o + 2
        if t == 'C': return data[o] != 0, o + 1
        if t == 'I': return struct.unpack_from('<i', data, o)[0], o + 4
        if t == 'F': return struct.unpack_from('<f', data, o)[0], o + 4
        if t == 'D': return struct.unpack_from('<d', data, o)[0], o + 8
        if t == 'L': return struct.unpack_from('<q', data, o)[0], o + 8
        if t in 'SR':
            n = struct.unpack_from('<I', data, o)[0]; o += 4
            b = data[o:o + n]
            return (b.decode('utf-8', 'replace') if t == 'S' else b), o + n
        if t in 'fdlib':
            n, enc, clen = struct.unpack_from('<III', data, o); o += 12
            raw = data[o:o + clen]; o += clen
            if enc: raw = zlib.decompress(raw)
            fmt = {'f': 'f', 'd': 'd', 'l': 'q', 'i': 'i', 'b': 'B'}[t]
            return list(struct.unpack('<%d%s' % (n, fmt), raw)), o
        raise ValueError(t)
    def node(o):
        if wide:
            end, nprops, plen = struct.unpack_from('<QQQ', data, o); o += 24
        else:
            end, nprops, plen = struct.unpack_from('<III', data, o); o += 12
        if end == 0: return None, o
        nl = data[o]; o += 1
        name = data[o:o + nl].decode(); o += nl
        props = []
        for _ in range(nprops):
            v, o = prop(o); props.append(v)
        kids = []
        while o < end:
            k, o2 = node(o)
            if k is None: o = o2; break
            kids.append(k); o = o2
        return (name, props, kids), end
    o = 27; top = []
    while o < len(data) - 200:
        n, o = node(o)
        if n is None: break
        top.append(n)
    return ver, top

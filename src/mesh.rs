//! CPU tile meshing: 32×32-quad tiles of the relief, at every LOD level.
//!
//! The voxel lattice follows the relief: every surface corner (lattice node) sits on
//! the relief at its own position, and neighbouring voxels share it, so the surface is
//! continuous, with no stairs. At level 0 one quad is one voxel and every vertex is a
//! real corner, user edits included; coarser levels sample every 2^level-th corner
//! with octaves truncated to the quad size.
//!
//! Vertex = 16 bytes: f32×3 position relative to the tile centre (f64 → f32 only after
//! subtracting a nearby origin) + octahedral normal in 2×snorm16. Lattice coordinates
//! are not stored: the vertex shader derives them from gl_VertexIndex.

use crate::planet::{self, FACES, N, VOXEL, warp};
use crate::terrain::{self, LAYERS, Partials, Terrain};
use glam::{DVec3, Vec3};

pub const TILE_Q: i64 = 32;
pub const GRID_V: usize = 33;
pub const GRID_VERTS: usize = GRID_V * GRID_V; // 1089
pub const SKIRT_VERTS: usize = 4 * GRID_V; // 132
pub const TILE_VERTS: usize = GRID_VERTS + SKIRT_VERTS; // 1221
const EXT: usize = GRID_V + 2; // grid with a 1-node ring for normals / neighbours
const EXT2: usize = EXT * EXT;

/// 20 bytes: position relative to the tile origin, octahedral normal, and material
/// inputs computed on the CPU (byte 0: landform slope, 0..90° → 0..255).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub normal: u32,
    pub material: u32,
}

/// "Steep" is judged at a fixed landform scale, not at the mesh resolution (which
/// changes with LOD): relief low-passed at 64 m, sampled on a global 32 m lattice.
const LANDFORM: i64 = 128; // voxels (32 m)
const LANDFORM_WL: f64 = 64.0;

fn pack_slope(deg: f64) -> u32 {
    (deg.clamp(0.0, 90.0) / 90.0 * 255.0).round() as u32
}

/// Quadtree key: face, level (0 = finest, quad = 1 voxel), tile x/y at that level.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TileKey {
    pub face: u8,
    pub level: u8,
    pub x: u32,
    pub y: u32,
}

/// Smallest level whose single tile covers a whole face.
pub const ROOT_LEVEL: u8 = {
    let mut l = 0;
    while (TILE_Q << l) < N {
        l += 1;
    }
    l
};

impl TileKey {
    #[inline(always)]
    pub fn step(&self) -> i64 {
        1i64 << self.level
    }
    #[inline(always)]
    pub fn span(&self) -> i64 {
        TILE_Q << self.level
    }
    /// Voxel-index extent on the face, clamped to the face size.
    #[inline(always)]
    pub fn extent(&self) -> (i64, i64, i64, i64) {
        let s = self.span();
        let x0 = self.x as i64 * s;
        let y0 = self.y as i64 * s;
        (x0, (x0 + s).min(N), y0, (y0 + s).min(N))
    }
    pub fn children(&self) -> impl Iterator<Item = TileKey> + '_ {
        let l = self.level - 1;
        let s = TILE_Q << l;
        (0..4u32).filter_map(move |c| {
            let x = self.x * 2 + (c & 1);
            let y = self.y * 2 + (c >> 1);
            ((x as i64) * s < N && (y as i64) * s < N).then_some(TileKey { face: self.face, level: l, x, y })
        })
    }
    /// Index (0..4) of this tile inside its parent.
    pub fn quadrant(&self) -> usize {
        (self.x & 1) as usize + 2 * (self.y & 1) as usize
    }
    /// Shortest wavelength worth evaluating for this tile (2 quads, Nyquist).
    pub fn min_wavelength(&self) -> f64 {
        2.0 * self.step() as f64 * VOXEL
    }
}

pub fn oct_encode(n: Vec3) -> u32 {
    let l1 = n.x.abs() + n.y.abs() + n.z.abs();
    let (mut x, mut y) = (n.x / l1, n.y / l1);
    if n.z < 0.0 {
        let sx = if x >= 0.0 { 1.0 } else { -1.0 };
        let sy = if y >= 0.0 { 1.0 } else { -1.0 };
        (x, y) = ((1.0 - y.abs()) * sx, (1.0 - x.abs()) * sy);
    }
    let q = |v: f32| ((v.clamp(-1.0, 1.0) * 32767.0).round() as i16) as u16 as u32;
    q(x) | (q(y) << 16)
}

/// Coarse tiles: identical topology for every tile (u16, base vertex per draw).
pub fn tile_indices() -> Vec<u16> {
    let mut idx = Vec::with_capacity(32 * 32 * 6 + 4 * 32 * 12);
    let g = |a: usize, b: usize| (b * GRID_V + a) as u16;
    for b in 0..32 {
        for a in 0..32 {
            let (v00, v10, v01, v11) = (g(a, b), g(a + 1, b), g(a, b + 1), g(a + 1, b + 1));
            idx.extend_from_slice(&[v00, v10, v11, v00, v11, v01]);
        }
    }
    // Skirts (crack fillers between LOD levels), emitted with both windings.
    for e in 0..4 {
        for t in 0..32 {
            let top = |t: usize| match e {
                0 => g(t, 0),
                1 => g(t, 32),
                2 => g(0, t),
                _ => g(32, t),
            };
            let s = |t: usize| (GRID_VERTS + e * GRID_V + t) as u16;
            let (t0, t1, s0, s1) = (top(t), top(t + 1), s(t), s(t + 1));
            idx.extend_from_slice(&[t0, t1, s1, t0, s1, s0, t0, s1, t1, t0, s0, s1]);
        }
    }
    idx
}

pub fn skirt_depth(level: u8) -> f64 {
    (1i64 << level) as f64 * VOXEL * 2.5
}

/// What a worker reports back besides the vertices.
#[derive(Clone, Copy, Debug)]
pub struct BuildInfo {
    pub center: DVec3,
    /// Height range (m) of the tile, and of each quadrant (for the children's bounds).
    pub h: (f64, f64),
    pub quads: [(f64, f64); 4],
}

/// Lattice nodes of a tile (with its 1-node ring), their directions and relief heights.
struct Nodes {
    cube: [[i64; 3]; EXT2],
    dir: [DVec3; EXT2],
    h: [f64; EXT2],
}

fn sample_nodes(t: &Terrain, key: TileKey, out: &mut Nodes) {
    let face = key.face as usize;
    let fc = FACES[face];
    let step = key.step();
    let (x0, x1, y0, y1) = key.extent();
    let span = key.span();

    // Node index along one axis for ext slot a ∈ [-1, 33]: clamped to the face inside
    // the tile (degenerate zero-area quads past the face edge); the ring is unclamped
    // and folded onto the neighbouring face by face_to_cube.
    let idx = |o: i64, a: i64| -> i64 {
        let raw = o + a * step;
        if (0..=32).contains(&a) {
            raw.min(N)
        } else if a == 33 && o + 32 * step >= N {
            N + step
        } else {
            raw
        }
    };
    let mut iu = [0i64; EXT];
    let mut iv = [0i64; EXT];
    let mut tu = [0f64; EXT];
    let mut tv = [0f64; EXT];
    for a in 0..EXT {
        iu[a] = idx(x0, a as i64 - 1);
        iv[a] = idx(y0, a as i64 - 1);
        // Separable equal-angle warp: 2×35 tan() per tile instead of 3 per node.
        tu[a] = warp(iu[a].clamp(0, N) as f64);
        tv[a] = warp(iv[a].clamp(0, N) as f64);
    }
    let wn = warp(if fc.n_pos { N } else { 0 } as f64);
    for b in 0..EXT {
        let j = iv[b];
        for a in 0..EXT {
            let i = iu[a];
            let e = b * EXT + a;
            let c = planet::face_to_cube(face, i, j);
            out.cube[e] = c;
            out.dir[e] = if (0..=N).contains(&i) && (0..=N).contains(&j) {
                // Same warp values as node_dir(): bit-identical across tiles and faces.
                let mut w = DVec3::ZERO;
                w[fc.u] = tu[a];
                w[fc.v] = tv[b];
                w[fc.n] = wn;
                w.normalize()
            } else {
                planet::node_dir(c, None)
            };
        }
    }

    // Long wavelengths vary so little across the tile that 4 corner evaluations +
    // bilinear interpolation are exact to < 10 µm. Not done on clamped border tiles.
    let min_wl = key.min_wavelength();
    let split = if x1 - x0 == span && y1 - y0 == span {
        t.split_wavelength(span as f64 * VOXEL)
    } else {
        f64::INFINITY
    };
    if split.is_finite() {
        let corner = |a: usize, b: usize| t.partials(out.dir[b * EXT + a], min_wl, split, f64::INFINITY);
        let (c00, c10, c01, c11) = (corner(1, 1), corner(33, 1), corner(1, 33), corner(33, 33));
        for b in 0..EXT {
            let fb = (b as f64 - 1.0) / 32.0;
            for a in 0..EXT {
                let fa = (a as f64 - 1.0) / 32.0;
                let e = b * EXT + a;
                let mut p: Partials = t.partials(out.dir[e], min_wl, 0.0, split);
                for l in 0..LAYERS {
                    let lo = c00[l] + (c10[l] - c00[l]) * fa;
                    let hi = c01[l] + (c11[l] - c01[l]) * fa;
                    p[l] += lo + (hi - lo) * fb;
                }
                out.h[e] = t.combine(&p);
            }
        }
    } else {
        for e in 0..EXT2 {
            out.h[e] = t.height(out.dir[e], min_wl);
        }
    }
}

fn range_into(r: &mut (f64, f64), v: f64) {
    r.0 = r.0.min(v);
    r.1 = r.1.max(v);
}

const EMPTY: (f64, f64) = (f64::MAX, f64::MIN);

/// Build one tile into `out` (exactly TILE_VERTS long). Corner edits are applied on
/// level-0 tiles only (sub-pixel anywhere else).
pub fn build_tile(key: TileKey, edits: &planet::Edits, t: &terrain::Terrain, out: &mut [Vertex]) -> BuildInfo {
    debug_assert_eq!(out.len(), TILE_VERTS);
    let mut nodes = Box::new(Nodes { cube: [[0; 3]; EXT2], dir: [DVec3::ZERO; EXT2], h: [0.0; EXT2] });
    sample_nodes(t, key, &mut nodes);
    let n = &*nodes;
    let use_edits = key.level == 0 && !edits.is_empty();
    let pos = |e: usize| {
        let ed = if use_edits { edits.get(n.cube[e], 0) } else { None };
        planet::surface_position(n.cube[e], n.dir[e], n.h[e], ed)
    };
    let mid = 17 * EXT + 17;
    let center = pos(mid);

    // Landform slope: on coarse tiles the mesh itself is already low-passed at that
    // scale; finer tiles interpolate a global lattice (identical across tiles).
    let (x0, _, y0, _) = key.extent();
    let step = key.step();
    let face = key.face as usize;
    let lattice = (step < LANDFORM).then(|| {
        let (li0, lj0) = (x0.div_euclid(LANDFORM), y0.div_euclid(LANDFORM));
        let (li1, lj1) = (((x0 + 32 * step).min(N)).div_euclid(LANDFORM) + 1, ((y0 + 32 * step).min(N)).div_euclid(LANDFORM) + 1);
        let w = (li1 - li0 + 1) as usize;
        let hs: Vec<f64> = (lj0..=lj1)
            .flat_map(|lj| (li0..=li1).map(move |li| (li, lj)))
            .map(|(li, lj)| t.height(planet::node_dir(planet::face_to_cube(face, li * LANDFORM, lj * LANDFORM), None), LANDFORM_WL))
            .collect();
        (li0, lj0, w, hs)
    });
    let slope_at = |a: usize, b: usize, nrm: DVec3, e: usize| -> f64 {
        match &lattice {
            None => nrm.dot(n.dir[e]).clamp(-1.0, 1.0).acos().to_degrees(),
            Some((li0, lj0, w, hs)) => {
                let (i, j) = ((x0 + a as i64 * step).min(N), (y0 + b as i64 * step).min(N));
                let (ci, cj) = (i.div_euclid(LANDFORM), j.div_euclid(LANDFORM));
                let (fx, fy) = ((i - ci * LANDFORM) as f64 / LANDFORM as f64, (j - cj * LANDFORM) as f64 / LANDFORM as f64);
                let k = ((cj - lj0) as usize) * w + (ci - li0) as usize;
                let (h00, h10, h01, h11) = (hs[k], hs[k + 1], hs[k + w], hs[k + w + 1]);
                let cell = LANDFORM as f64 * VOXEL;
                let gx = ((h10 - h00) * (1.0 - fy) + (h11 - h01) * fy) / cell;
                let gy = ((h01 - h00) * (1.0 - fx) + (h11 - h10) * fx) / cell;
                (gx * gx + gy * gy).sqrt().atan().to_degrees()
            }
        }
    };

    let mut h = EMPTY;
    let mut quads = [EMPTY; 4];
    for b in 0..GRID_V {
        for a in 0..GRID_V {
            let e = (b + 1) * EXT + a + 1;
            let hv = n.h[e];
            range_into(&mut h, hv);
            for (q, r) in quads.iter_mut().enumerate() {
                let (qa, qb) = (q & 1, q >> 1);
                if (qa * 16..=qa * 16 + 16).contains(&a) && (qb * 16..=qb * 16 + 16).contains(&b) {
                    range_into(r, hv);
                }
            }
            let p = pos(e);
            let nrm = (pos(e + 1) - pos(e - 1)).cross(pos(e + EXT) - pos(e - EXT));
            let nrm = if nrm.length_squared() > 1e-30 { nrm.normalize() } else { n.dir[e] };
            out[b * GRID_V + a] = Vertex {
                pos: (p - center).as_vec3().to_array(),
                normal: oct_encode(nrm.as_vec3()),
                material: pack_slope(slope_at(a, b, nrm, e)),
            };
        }
    }

    let depth = skirt_depth(key.level);
    for s in 0..4 {
        for t in 0..GRID_V {
            let (a, b) = match s {
                0 => (t, 0),
                1 => (t, 32),
                2 => (0, t),
                _ => (32, t),
            };
            let e = (b + 1) * EXT + a + 1;
            let ps = pos(e) - n.dir[e] * depth;
            out[GRID_VERTS + s * GRID_V + t] =
                Vertex { pos: (ps - center).as_vec3().to_array(), ..out[b * GRID_V + a] };
        }
    }
    BuildInfo { center, h: (h.0 - depth, h.1 + VOXEL), quads }
}

pub const fn tile_indices_len() -> u32 {
    (32 * 32 * 6 + 4 * 32 * 12) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_level_covers_face() {
        assert!((TILE_Q << ROOT_LEVEL) >= N);
        assert!((TILE_Q << (ROOT_LEVEL - 1)) < N);
    }

    #[test]
    fn indices_fit() {
        let i = tile_indices();
        assert_eq!(i.len() as u32, tile_indices_len());
        assert!(i.iter().all(|&v| (v as usize) < TILE_VERTS));
    }

    #[test]
    fn tiles_are_finite_everywhere() {
        let mut out = vec![Vertex::default(); TILE_VERTS];
        let last = ((N - 1) / TILE_Q) as u32;
        for face in 0..6u8 {
            for key in [
                TileKey { face, level: ROOT_LEVEL, x: 0, y: 0 },
                TileKey { face, level: 0, x: 0, y: 0 },
                TileKey { face, level: 0, x: last, y: last },
                TileKey { face, level: 7, x: 3, y: 1000 },
            ] {
                let info = build_tile(key, &planet::Edits::default(), terrain::terrain(), &mut out);
                assert!(info.center.is_finite() && info.h.0 <= info.h.1);
                for v in &out {
                    assert!(v.pos.iter().all(|x| x.is_finite()), "{key:?}");
                }
            }
        }
    }

    #[test]
    fn neighbouring_tiles_agree_on_shared_nodes() {
        // Shared border nodes must get the same direction and relief from both tiles,
        // even though each tile interpolates its long wavelengths from its own corners.
        let t = terrain::terrain();
        let mk = || Box::new(Nodes { cube: [[0; 3]; EXT2], dir: [DVec3::ZERO; EXT2], h: [0.0; EXT2] });
        let (mut a, mut b) = (mk(), mk());
        sample_nodes(t, TileKey { face: 2, level: 0, x: 700_000, y: 500_000 }, &mut a);
        sample_nodes(t, TileKey { face: 2, level: 0, x: 700_001, y: 500_000 }, &mut b);
        for j in 1..34 {
            let (ea, eb) = (j * EXT + 33, j * EXT + 1);
            assert_eq!(a.cube[ea], b.cube[eb]);
            assert_eq!(a.dir[ea], b.dir[eb]);
            assert!((a.h[ea] - b.h[eb]).abs() < 1e-9, "{}", a.h[ea] - b.h[eb]);
        }
    }

    /// The relief shears voxels; report how much (edge length in voxels between
    /// neighbouring surface corners) over 400 random voxel tiles.
    #[test]
    fn voxel_stretch_on_relief() {
        use crate::planet::VOXEL_REACH;
        let edits = planet::Edits::default();
        let mut out = vec![Vertex::default(); TILE_VERTS];
        let (mut max, mut over, mut total) = (0f64, 0usize, 0usize);
        let tiles_per_edge = (N / TILE_Q) as u64;
        for t in 0..400u64 {
            let r = |k: u64| (t + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(k as u32) >> 8;
            let key = TileKey {
                face: (t % 6) as u8,
                level: 0,
                x: (r(7) % (tiles_per_edge - 1)) as u32,
                y: (r(29) % (tiles_per_edge - 1)) as u32,
            };
            build_tile(key, &edits, terrain::terrain(), &mut out);
            for b in 0..GRID_V {
                for a in 0..GRID_V {
                    let p = Vec3::from(out[b * GRID_V + a].pos);
                    for (da, db) in [(1, 0), (0, 1)] {
                        if a + da < GRID_V && b + db < GRID_V {
                            let q = Vec3::from(out[(b + db) * GRID_V + a + da].pos);
                            let l = (p - q).length() as f64 / VOXEL;
                            max = max.max(l);
                            over += (l > 2.0 * VOXEL_REACH) as usize;
                            total += 1;
                        }
                    }
                }
            }
        }
        let frac = over as f64 / total as f64;
        // Two corners each within 1.5 cells of the voxel's centre: an edge is 3 cells
        // at most.
        println!("voxel edges: max ×{max:.3}, {:.4}% over ×3 ({over}/{total})", frac * 100.0);
        assert_eq!(over, 0);
    }
}

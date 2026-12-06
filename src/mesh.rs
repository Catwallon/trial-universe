//! CPU tile meshing. One tile = 32×32 quads of a cube-sphere face at some LOD level.
//! At level 0 one quad is exactly one voxel and every mesh vertex IS a (possibly moved)
//! voxel corner, so drawn voxel borders follow the real deformed lattice.
//!
//! Vertex = 16 bytes: f32×3 position relative to the tile centre (f64 -> f32 only after
//! subtracting a nearby origin, so 2.5 mm stays exact 63 km from the planet centre)
//! + octahedral normal in 2×snorm16. Grid coordinates are NOT stored: the vertex
//! shader derives them from gl_VertexIndex.

use crate::planet::{self, FACES, N, RADIUS, VOXEL, warp};
use glam::{DVec3, Vec3};

pub const TILE_Q: i64 = 32;
pub const GRID_V: usize = 33;
pub const GRID_VERTS: usize = GRID_V * GRID_V; // 1089
pub const SKIRT_VERTS: usize = 4 * GRID_V; // 132
pub const TILE_VERTS: usize = GRID_VERTS + SKIRT_VERTS; // 1221
const EXT: usize = GRID_V + 2; // grid with a 1-node ring for normals

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub normal: u32,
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

/// Shared index buffer: identical topology for every tile (u16, base vertex per draw).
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
    (1i64 << level) as f64 * VOXEL * 1.5
}

/// Build one tile into `out` (exactly TILE_VERTS long). Returns the f64 tile origin.
pub fn build_tile(key: TileKey, edits: &planet::Edits, out: &mut [Vertex]) -> DVec3 {
    debug_assert_eq!(out.len(), TILE_VERTS);
    let face = key.face as usize;
    let fc = FACES[face];
    let step = key.step();
    let (x0, x1, y0, y1) = key.extent();

    // Node index along one axis for ext-grid slot a ∈ [-1, 33]. Inside the tile indices
    // are clamped to the face (degenerate zero-area quads past the face edge); the ring
    // is left unclamped and folded onto the neighbouring face by face_to_cube.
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
        // Separable equal-angle warp: 2×35 tan() per tile instead of 3 per vertex.
        tu[a] = warp(iu[a].clamp(0, N) as f64);
        tv[a] = warp(iv[a].clamp(0, N) as f64);
    }
    let nsign = if fc.n_pos { 1.0 } else { -1.0 };
    let has_edits = !edits.is_empty();

    let mut ext = [DVec3::ZERO; EXT * EXT];
    for b in 0..EXT {
        let j = iv[b];
        let jin = (0..=N).contains(&j);
        for a in 0..EXT {
            let i = iu[a];
            let inr = jin && (0..=N).contains(&i);
            let off = if has_edits { edits.get(planet::face_to_cube(face, i, j), 0) } else { None };
            ext[b * EXT + a] = if inr && off.is_none() {
                let mut w = DVec3::ZERO;
                w[fc.u] = tu[a];
                w[fc.v] = tv[b];
                w[fc.n] = nsign;
                w.normalize() * RADIUS
            } else {
                planet::node_position(planet::face_to_cube(face, i, j), 0, off)
            };
        }
    }

    let center = planet::node_position(planet::face_to_cube(face, (x0 + x1) / 2, (y0 + y1) / 2), 0, None);

    for b in 0..GRID_V {
        for a in 0..GRID_V {
            let e = (b + 1) * EXT + a + 1;
            let p = ext[e];
            let du = ext[e + 1] - ext[e - 1];
            let dv = ext[e + EXT] - ext[e - EXT];
            let n = du.cross(dv);
            let n = if n.length_squared() > 1e-30 { n.normalize() } else { p.normalize() };
            out[b * GRID_V + a] = Vertex { pos: (p - center).as_vec3().to_array(), normal: oct_encode(n.as_vec3()) };
        }
    }

    let depth = skirt_depth(key.level);
    for e in 0..4 {
        for t in 0..GRID_V {
            let (a, b) = match e {
                0 => (t, 0),
                1 => (t, 32),
                2 => (0, t),
                _ => (32, t),
            };
            let p = ext[(b + 1) * EXT + a + 1];
            let ps = p - p.normalize() * depth;
            out[GRID_VERTS + e * GRID_V + t] =
                Vertex { pos: (ps - center).as_vec3().to_array(), normal: out[b * GRID_V + a].normal };
        }
    }
    center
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
        assert_eq!(i.len(), 32 * 32 * 6 + 4 * 32 * 12);
        assert!(i.iter().all(|&v| (v as usize) < TILE_VERTS));
    }

    #[test]
    fn tiles_are_finite_everywhere() {
        let edits = planet::Edits::default();
        let mut out = vec![Vertex::default(); TILE_VERTS];
        let last = ((N - 1) / TILE_Q) as u32;
        for face in 0..6u8 {
            for key in [
                TileKey { face, level: ROOT_LEVEL, x: 0, y: 0 },
                TileKey { face, level: 0, x: 0, y: 0 },
                TileKey { face, level: 0, x: last, y: last },
                TileKey { face, level: 7, x: 3, y: 1000 },
            ] {
                let c = build_tile(key, &edits, &mut out);
                assert!(c.is_finite());
                for v in &out {
                    assert!(v.pos.iter().all(|x| x.is_finite()), "{key:?}");
                }
            }
        }
    }

    #[test]
    fn finest_tile_quads_are_voxels() {
        let edits = planet::Edits::default();
        let mut out = vec![Vertex::default(); TILE_VERTS];
        let key = TileKey { face: 2, level: 0, x: 600_000, y: 600_000 };
        build_tile(key, &edits, &mut out);
        let a = Vec3::from(out[0].pos);
        let b = Vec3::from(out[1].pos);
        assert!(((a - b).length() as f64 - VOXEL).abs() < 2e-5);
    }
}

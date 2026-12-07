//! Planet geometry: cube-sphere voxel lattice + sparse deformable corners.
//!
//! Scale: 1/100 Earth -> R = 63 710 m. Voxels of 25 cm.
//! Surface voxels ≈ 8e11, volume voxels ≈ 7e19: nothing can be stored explicitly.
//! The undeformed sphere is therefore *implicit* (an analytic function of the lattice
//! indices) and only corners that were moved are stored, sparsely.
//!
//! Lattice: each of the 6 cube faces is split into N×N cells with an equal-angle
//! (tan) warp so cells stay nearly square on the sphere. A lattice node (voxel corner)
//! is identified by its *integer cube coordinates* (X,Y,Z) ∈ [0,N]³ (on the cube
//! surface) plus a radial layer k. Nodes on cube edges/corners therefore have exactly
//! one ID no matter which face asks for them: seams are exact by construction, no
//! canonicalisation tables.

use glam::DVec3;
use rustc_hash::FxHashMap;
use std::f64::consts::FRAC_PI_4;

pub const EARTH_RADIUS_M: f64 = 6_371_000.0;
pub const RADIUS: f64 = EARTH_RADIUS_M / 100.0; // 63 710 m
pub const VOXEL: f64 = 0.25; // 25 cm
/// Cells per cube-face edge: a quarter great circle / 25 cm.
pub const N: i64 = 400_302;
pub const NF: f64 = N as f64;

/// Voxel rule: a voxel spans ±0.5 cell around its centre, and each of its corners may
/// go anywhere within ±1.5 cell of that centre (up to one cell past its own faces, never
/// further). A lattice corner is shared by the 8 voxels around it, whose allowed boxes
/// intersect in ±1 cell around the corner's rest position: that is its travel, on each
/// axis — guaranteed locally, without any constraint solver.
pub const VOXEL_REACH: f64 = 1.5;
pub const CORNER_TRAVEL: f64 = VOXEL_REACH - 0.5;
/// Corner offsets are quantised to i8: 127 steps = 1 cell (≈ 2 mm resolution).
pub const Q: f64 = CORNER_TRAVEL / 127.0;

/// Face frame: normal axis `n` (sign `n_pos`), tangent axes `u`,`v` with u × v = outward
/// normal, so the same triangle winding is front-facing on every face.
#[derive(Clone, Copy, Debug)]
pub struct Face {
    pub n: usize,
    pub u: usize,
    pub v: usize,
    pub n_pos: bool,
}

pub const FACES: [Face; 6] = [
    Face { n: 0, u: 1, v: 2, n_pos: true },  // +X : Y×Z = +X
    Face { n: 0, u: 2, v: 1, n_pos: false }, // -X : Z×Y = -X
    Face { n: 1, u: 2, v: 0, n_pos: true },  // +Y : Z×X = +Y
    Face { n: 1, u: 0, v: 2, n_pos: false }, // -Y : X×Z = -Y
    Face { n: 2, u: 0, v: 1, n_pos: true },  // +Z : X×Y = +Z
    Face { n: 2, u: 1, v: 0, n_pos: false }, // -Z : Y×X = -Z
];

/// Equal-angle warp of one cube coordinate in [0,N] to the gnomonic plane [-1,1].
#[inline(always)]
pub fn warp(c: f64) -> f64 {
    ((2.0 * c / NF - 1.0) * FRAC_PI_4).tan()
}

/// Face-local node (i,j) → integer cube coordinates. Indices outside [0,N] are folded
/// over the cube edge onto the neighbouring face (used for normals at face borders).
#[inline]
pub fn face_to_cube(face: usize, i: i64, j: i64) -> [i64; 3] {
    let f = FACES[face];
    let mut inward = 0i64;
    let mut fold = |x: i64| -> i64 {
        if x < 0 {
            inward += -x;
            0
        } else if x > N {
            inward += x - N;
            N
        } else {
            x
        }
    };
    let mut c = [0i64; 3];
    c[f.u] = fold(i);
    c[f.v] = fold(j);
    c[f.n] = if f.n_pos { N - inward } else { inward };
    c
}

#[inline(always)]
fn is_boundary(x: i64) -> bool {
    x == 0 || x == N
}

/// Unit direction of a lattice node, with an optional lateral corner offset
/// `[dX, dY, dZ]` (units of `Q` cells, cube axes).
pub fn node_dir(c: [i64; 3], lat: Option<[i8; 3]>) -> DVec3 {
    let mut f = [c[0] as f64, c[1] as f64, c[2] as f64];
    if let Some(o) = lat {
        let b = [is_boundary(c[0]), is_boundary(c[1]), is_boundary(c[2])];
        for a in 0..3 {
            f[a] += o[a] as f64 * Q;
        }
        // A corner pushed past a cube edge continues onto the neighbouring face.
        for a in 0..3 {
            let e = if f[a] > NF {
                let e = f[a] - NF;
                f[a] = NF;
                e
            } else if f[a] < 0.0 {
                let e = -f[a];
                f[a] = 0.0;
                e
            } else {
                0.0
            };
            if e > 0.0 {
                for o2 in 0..3 {
                    if o2 != a && b[o2] {
                        if c[o2] == N { f[o2] -= e } else { f[o2] += e }
                    }
                }
            }
        }
    }
    DVec3::new(warp(f[0]), warp(f[1]), warp(f[2])).normalize()
}

/// World position (planet-centred, metres, f64) of a lattice node at radial layer k,
/// with optional corner offset `[dX, dY, dZ, dR]` (units of `Q` cells).
#[cfg(test)]
pub fn node_position(c: [i64; 3], k: i64, off: Option<[i8; 4]>) -> DVec3 {
    let lat = off.map(|o| [o[0], o[1], o[2]]);
    let dr = off.map_or(0.0, |o| o[3] as f64 * Q);
    node_dir(c, lat) * (RADIUS + (k as f64 + dr) * VOXEL)
}

/// Surface corner position: the lattice follows the relief, so the corner of node `c`
/// sits at relief height `h` (m) along its direction. User edits move it by up to
/// ±1 cell on each axis on top of that (the voxel rule).
pub fn surface_position(c: [i64; 3], dir: DVec3, h: f64, edit: Option<[i8; 4]>) -> DVec3 {
    match edit {
        Some(o) => {
            let dir = if o[0] != 0 || o[1] != 0 || o[2] != 0 { node_dir(c, Some([o[0], o[1], o[2]])) } else { dir };
            dir * (RADIUS + h + o[3] as f64 * Q * VOXEL)
        }
        None => dir * (RADIUS + h),
    }
}

/// Continuous face coordinates of a direction: (face, i, j) in cells.
pub fn face_coords(p: DVec3) -> (usize, f64, f64) {
    let a = p.abs();
    let n = if a.x >= a.y && a.x >= a.z { 0 } else if a.y >= a.z { 1 } else { 2 };
    let face = n * 2 + (p[n] < 0.0) as usize;
    let f = FACES[face];
    let g = |ax: usize| ((p[ax] / a[n]).atan() / FRAC_PI_4 + 1.0) * 0.5 * NF;
    (face, g(f.u), g(f.v))
}

/// Nearest surface node to a direction. Returns (face, cube coords).
#[cfg(test)]
pub fn nearest_node(p: DVec3) -> (usize, [i64; 3]) {
    let a = p.abs();
    let n = if a.x >= a.y && a.x >= a.z { 0 } else if a.y >= a.z { 1 } else { 2 };
    let neg = p[n] < 0.0;
    let face = n * 2 + neg as usize;
    let mut c = [0i64; 3];
    for ax in 0..3 {
        c[ax] = if ax == n {
            if neg { 0 } else { N }
        } else {
            let t = (p[ax] / a[n]).atan() / FRAC_PI_4; // [-1,1]
            (((t + 1.0) * 0.5 * NF).round() as i64).clamp(0, N)
        };
    }
    (face, c)
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct NodeKey {
    pub c: [u32; 3],
    pub k: i32,
}

impl NodeKey {
    #[inline(always)]
    pub fn new(c: [i64; 3], k: i64) -> Self {
        NodeKey { c: [c[0] as u32, c[1] as u32, c[2] as u32], k: k as i32 }
    }
}

/// Sparse store of moved corners. 4 bytes of payload per moved corner; untouched
/// corners cost nothing.
#[derive(Default)]
pub struct Edits {
    map: FxHashMap<NodeKey, [i8; 4]>,
}

impl Edits {
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
    pub fn len(&self) -> usize {
        self.map.len()
    }
    #[inline(always)]
    pub fn get(&self, c: [i64; 3], k: i64) -> Option<[i8; 4]> {
        self.map.get(&NodeKey::new(c, k)).copied()
    }
    pub fn clear(&mut self) {
        self.map.clear();
    }
    pub fn reset(&mut self, c: [i64; 3], k: i64) {
        self.map.remove(&NodeKey::new(c, k));
    }

    /// Move a corner by `delta` (units of Q, cube axes X,Y,Z + radial), clamped so the
    /// voxel rule always holds (±1 cell of travel per axis).
    pub fn nudge(&mut self, c: [i64; 3], k: i64, delta: [i32; 4]) {
        let key = NodeKey::new(c, k);
        let cur = self.map.get(&key).copied().unwrap_or([0; 4]);
        let nb = (0..3).filter(|&a| is_boundary(c[a])).count();
        let mut out = [0i8; 4];
        for a in 0..4 {
            // A face-interior node cannot move along its face normal (that would leave
            // the sphere's tangent plane); edge/corner nodes use those axes to slide
            // onto the adjacent faces.
            if a < 3 && nb == 1 && is_boundary(c[a]) {
                continue;
            }
            out[a] = (cur[a] as i32 + delta[a]).clamp(-127, 127) as i8;
        }
        if out == [0; 4] {
            self.map.remove(&key);
        } else {
            self.map.insert(key, out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voxel_size_is_25_cm() {
        let arc = std::f64::consts::FRAC_PI_2 * RADIUS;
        assert!((arc / NF - VOXEL).abs() < 1e-5);
    }

    #[test]
    fn faces_are_right_handed() {
        for f in FACES {
            let mut u = DVec3::ZERO;
            u[f.u] = 1.0;
            let mut v = DVec3::ZERO;
            v[f.v] = 1.0;
            let n = u.cross(v);
            assert_eq!(n[f.n], if f.n_pos { 1.0 } else { -1.0 });
        }
    }

    #[test]
    fn seams_share_nodes_and_positions() {
        // Walk across the +Z / +X edge: node (N, j) on +Z face must be node (?, ?) on +X.
        let j = N / 3;
        let a = face_to_cube(4, N, j); // +Z: u = X, v = Y
        let b = face_to_cube(0, j, N); // +X: u = Y, v = Z
        assert_eq!(a, b);
        // Folding one step past the edge lands one step into the neighbour face.
        let f = face_to_cube(4, N + 1, j);
        assert_eq!(f, face_to_cube(0, j, N - 1));
        let pa = node_position(a, 0, None);
        assert!((pa.length() - RADIUS).abs() < 1e-6);
    }

    #[test]
    fn nearest_node_roundtrip() {
        for &(face, i, j) in &[(0usize, 17i64, 99i64), (3, N / 2, N / 3), (5, N - 2, 1)] {
            let c = face_to_cube(face, i, j);
            let p = node_position(c, 0, None);
            assert_eq!(nearest_node(p).1, c);
        }
    }

    #[test]
    fn neighbours_are_one_voxel_apart() {
        let c0 = face_to_cube(2, N / 2, N / 2);
        let c1 = face_to_cube(2, N / 2 + 1, N / 2);
        let d = (node_position(c0, 0, None) - node_position(c1, 0, None)).length();
        assert!((d - VOXEL).abs() < 1e-6, "d = {d}");
    }

    #[test]
    fn corners_stay_within_their_voxels_reach() {
        // Push two neighbouring corners as far apart as possible, and one corner of a
        // voxel diagonally: every corner stays within 1.5 cells of the centre of each
        // voxel it belongs to, and can reach exactly that.
        let mut e = Edits::default();
        let (i, j) = (N / 2, N / 2);
        let c0 = face_to_cube(4, i, j);
        let c1 = face_to_cube(4, i + 1, j);
        e.nudge(c0, 0, [-10_000, 0, 0, 0]);
        e.nudge(c1, 0, [10_000, 0, 0, -10_000]);
        let rest = |c| node_position(c, 0, None);
        let moved = |c| node_position(c, 0, e.get(c, 0));
        assert!(((moved(c0) - rest(c0)).length() / VOXEL - 1.0).abs() < 1e-3);
        let d1 = (moved(c1) - rest(c1)) / VOXEL;
        assert!((d1.length() - 2f64.sqrt()).abs() < 1e-3, "{d1}");
        // Edge between them, along the face: 1 cell at rest, 3 at most.
        let up = rest(c0).normalize();
        let e = moved(c0) - moved(c1);
        let d = (e - up * e.dot(up)).length();
        assert!(d <= 3.0 * VOXEL * 1.001 && d > 2.9 * VOXEL, "edge = {} voxels", d / VOXEL);
        // Centre of the voxel between c0 and c1 (layer below): c0's offset per axis
        // stays within 1.5 cells of it.
        let centre = (rest(c0) + rest(c1) + rest(face_to_cube(4, i, j + 1)) + rest(face_to_cube(4, i + 1, j + 1))) / 4.0
            - rest(c0).normalize() * VOXEL * 0.5;
        for c in [c0, c1] {
            let o = moved(c) - centre;
            let x = DVec3::X;
            let y = up.cross(x);
            for ax in [x, y, up] {
                assert!(o.dot(ax).abs() <= VOXEL_REACH * VOXEL * 1.01, "{}", o.dot(ax) / VOXEL);
            }
        }
    }

    #[test]
    fn edge_node_slides_onto_neighbour_face() {
        let mut e = Edits::default();
        let c = face_to_cube(4, N, N / 2); // on the +Z/+X edge
        e.nudge(c, 0, [127, 0, 0, 0]); // push X past N -> fold onto +X (Z decreases)
        let p = node_position(c, 0, e.get(c, 0));
        let p0 = node_position(c, 0, None);
        assert!(p.z < p0.z);
        assert!(((p - p0).length() / VOXEL - 1.0).abs() < 0.01);
    }
}

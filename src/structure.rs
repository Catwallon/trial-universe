//! Voxel structures: buildings made of their own voxels, independent of the planet's
//! lattice. A structure is a dense box of voxels in its own frame (x, y horizontal,
//! z up), each voxel holding a material index (0 = empty). It is placed on the planet
//! by an anchor (ground point) and a rotation about the local vertical; the planet's
//! voxels and corners are not touched.
//!
//! **Deformable corners, same rule as the planet** (`planet.rs`): a voxel spans ±0.5
//! voxel around its centre and each of its corners may go anywhere within ±1.5 voxel of
//! that centre. A lattice corner is shared by the solid voxels around it and must
//! satisfy all of them: ±1 voxel when it has solid voxels on both sides along an axis,
//! up to 2 voxels away from a lone voxel's side. This is what lets voxels make round
//! surfaces, slopes and bars thinner than a voxel.
//!
//! A structure is described by a shape (a signed distance field: negative inside, in
//! metres) and a material function. Every level of detail is voxelised from it, then
//! each corner of the visible faces is pulled onto the shape's true surface (Newton
//! steps along the gradient), clamped by the rule above. Vertex normals come from the
//! gradient (smooth) except across sharp edges (the face's own normal), ambient
//! occlusion from the distance field. Faces still lying on the voxel grid (flat,
//! undeformed or uniformly shifted) are merged into greedy rectangles, then each level
//! is simplified (edge collapses within `SIMPLIFY_ERROR` voxels of that level).
//! Materials stay in the voxels: the fragment shader looks them up under the surface.
//!
//! Rendering: drawn instanced (`city.rs` places the instances, `shaders/structure.*`
//! shade them). Materials are a fixed palette mirrored in `shaders/structure.frag`.

use glam::DVec3;
use std::f64::consts::{FRAC_1_SQRT_2 as S2, PI, TAU};

/// Materials (index into the palette of `shaders/structure.frag`).
pub const EMPTY: u8 = 0;
pub const CONCRETE: u8 = 1;
pub const PANEL: u8 = 2;
pub const DARK_METAL: u8 = 3;
pub const GLASS: u8 = 4;
pub const WINDOW_LIT: u8 = 5;
pub const STRIP_CYAN: u8 = 6;
pub const BEACON: u8 = 7;
pub const GOLD: u8 = 8;
pub const PAD: u8 = 9;
pub const GRILLE: u8 = 10;
pub const LAMP: u8 = 11;
pub const STONE: u8 = 12;
pub const WINDOW_COOL: u8 = 13;
#[cfg(test)]
const MATERIALS: usize = 14;

/// Levels of detail: level k has voxels 2^k times larger.
pub const LODS: usize = 8;

/// Voxel rule (see the module doc): reach of a corner from its voxel's centre, in voxels.
pub const VOXEL_REACH: f64 = 1.5;

/// Vertex positions: units of 1/SUB finest voxel, shifted by MARGIN finest voxels so
/// corners pulled outside the box stay positive.
const SUB: f64 = 32.0;
const MARGIN: f64 = 256.0;

/// A structure: shape and materials, both in the model frame (m).
pub trait Shape: Sync {
    /// Signed distance to the surface (m), negative inside.
    fn sdf(&self, p: DVec3) -> f64;
    /// Material of a solid voxel whose centre is `p`.
    fn material(&self, p: DVec3) -> u8;
}

/// A dense box of voxels, one material byte each.
pub struct Model {
    pub dims: [usize; 3],
    /// Edge of one voxel (m).
    pub voxel: f64,
    /// Model-frame position (m) of the corner of voxel (0, 0, 0); the anchor (ground
    /// point under the centre) is the model frame's origin.
    pub origin: [f64; 3],
    pub data: Vec<u8>,
}

/// Run `f(i)` for i in 0..n on all cores, results in order.
fn par_map<T: Send + Default + Clone>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let mut out = vec![T::default(); n];
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let per = n.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (c, chunk) in out.chunks_mut(per).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (i, v) in chunk.iter_mut().enumerate() {
                    *v = f(c * per + i);
                }
            });
        }
    });
    out
}

impl Model {
    #[inline(always)]
    fn idx(&self, x: usize, y: usize, z: usize) -> usize {
        x + self.dims[0] * (y + self.dims[1] * z)
    }

    /// Material at a voxel; empty outside the box.
    #[inline(always)]
    pub fn get(&self, x: i64, y: i64, z: i64) -> u8 {
        if x < 0 || y < 0 || z < 0 || x >= self.dims[0] as i64 || y >= self.dims[1] as i64 || z >= self.dims[2] as i64 {
            return EMPTY;
        }
        self.data[self.idx(x as usize, y as usize, z as usize)]
    }

    #[inline(always)]
    fn solid(&self, x: i64, y: i64, z: i64) -> bool {
        self.get(x, y, z) != EMPTY
    }

    /// Model-frame position (m) of a lattice corner.
    fn corner_pos(&self, c: [i64; 3]) -> DVec3 {
        DVec3::new(
            self.origin[0] + c[0] as f64 * self.voxel,
            self.origin[1] + c[1] as f64 * self.voxel,
            self.origin[2] + c[2] as f64 * self.voxel,
        )
    }

    /// Voxelise a shape: a voxel is solid when its centre lies within half a voxel of
    /// the shape (so bars thinner than a voxel still get a connected row of voxels; the
    /// corners then pull the surface back onto the shape). Its material is the shape's,
    /// sampled at a hashed point of the voxel at coarse levels (a facade keeps its
    /// average look from afar: as many lit windows, as much glass and metal).
    pub fn voxelize(shape: &dyn Shape, dims: [usize; 3], voxel: f64, origin: [f64; 3], level: usize) -> Model {
        let layer = dims[0] * dims[1];
        let data = par_map(dims[2], |z| {
            let mut row = vec![EMPTY; layer];
            for y in 0..dims[1] {
                for x in 0..dims[0] {
                    let c = |k: usize, a: usize| origin[a] + (k as f64 + 0.5) * voxel;
                    let p = DVec3::new(c(x, 0), c(y, 1), c(z, 2));
                    if shape.sdf(p) < 0.5 * voxel {
                        let q = if level == 0 {
                            p
                        } else {
                            let j = |s| (rnd(x as i32, y as i32, z as i32 * 8 + s + 1000 * level as i32) - 0.5) * voxel;
                            p + DVec3::new(j(0), j(1), j(2))
                        };
                        let m = shape.material(q);
                        row[x + dims[0] * y] = if m == EMPTY { CONCRETE } else { m };
                    }
                }
            }
            row
        });
        Model { dims, voxel, origin, data: data.concat() }
    }
}

/// 12 bytes: position in 1/SUB finest voxels (+MARGIN) and octahedral normal
/// (2 × u8 in `pos[3]`); ambient occlusion (0..3) in `attr[0]`. Materials are not in the
/// vertices (they would split the mesh at every voxel): the fragment shader looks them
/// up in the level's voxels (`Meshes::materials`), so the mesh simplifies freely.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct SVertex {
    pub pos: [u16; 4],
    pub attr: [u8; 4],
}

/// One level of detail inside the shared vertex / index buffers.
#[derive(Clone, Copy, Default, Debug)]
pub struct MeshRange {
    pub first_index: u32,
    pub index_count: u32,
    pub vertex_offset: i32,
}

/// Face directions: normal axis, sign, and two tangent axes (a, b) with a × b = n, so
/// (p, p+a, p+a+b) winds the same way as the terrain's front faces.
const DIRS: [(usize, i64, usize, usize); 6] = [(0, 1, 1, 2), (0, -1, 2, 1), (1, 1, 2, 0), (1, -1, 0, 2), (2, 1, 0, 1), (2, -1, 1, 0)];

/// A surface corner after deformation.
#[derive(Clone, Copy, Default)]
struct Corner {
    /// Displacement from the rest position (m).
    disp: DVec3,
    /// Unit gradient of the shape there.
    n: DVec3,
    /// Ambient occlusion, 0 (dark) to 3 (open).
    ao: u8,
}

/// Distance and gradient by a tetrahedron of 4 samples.
fn sdf_grad(shape: &dyn Shape, p: DVec3, e: f64) -> (f64, DVec3) {
    let k = [DVec3::new(1.0, -1.0, -1.0), DVec3::new(-1.0, -1.0, 1.0), DVec3::new(-1.0, 1.0, -1.0), DVec3::new(1.0, 1.0, 1.0)];
    let mut g = DVec3::ZERO;
    let mut d = 0.0;
    for k in k {
        let f = shape.sdf(p + k * e);
        g += k * f;
        d += f;
    }
    (d * 0.25, g / (4.0 * e))
}

/// Pull a corner onto the surface, within the box the voxel rule allows (`lo`, `hi`:
/// displacement bounds per axis, m).
fn deform(shape: &dyn Shape, p0: DVec3, voxel: f64, lo: DVec3, hi: DVec3) -> Corner {
    let e = 0.04 * voxel;
    let mut p = p0;
    for _ in 0..5 {
        // Exact distance (on the surface, nothing moves); gradient from 4 samples.
        let d = shape.sdf(p);
        if d.abs() < 1e-3 * voxel {
            break;
        }
        let g = sdf_grad(shape, p, e).1;
        let g2 = g.length_squared();
        if g2 < 1e-12 {
            break;
        }
        p -= g * (d / g2);
        p = p0 + (p - p0).clamp(lo, hi);
    }
    let (_, g) = sdf_grad(shape, p, e);
    let n = g.try_normalize().unwrap_or(DVec3::Z);
    // Occlusion: how much of the shape lies within a few voxels along the normal.
    let mut occ = 0.0;
    for (h, w) in [(0.6, 0.5), (1.5, 0.3), (4.0, 0.2)] {
        let h = h * voxel;
        occ += w * ((h - shape.sdf(p + n * h)) / h).clamp(0.0, 1.0);
    }
    let ao = ((1.0 - occ) * 3.0 + 0.5).clamp(0.0, 3.0) as u8;
    Corner { disp: p - p0, n, ao }
}

fn oct_u8(n: DVec3) -> u16 {
    let l1 = n.x.abs() + n.y.abs() + n.z.abs();
    let (mut x, mut y) = (n.x / l1, n.y / l1);
    if n.z < 0.0 {
        let (sx, sy) = (if x >= 0.0 { 1.0 } else { -1.0 }, if y >= 0.0 { 1.0 } else { -1.0 });
        (x, y) = ((1.0 - y.abs()) * sx, (1.0 - x.abs()) * sy);
    }
    let q = |v: f64| ((v.clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0).round() as u16;
    q(x) | q(y) << 8
}

/// Mesh one level: visible faces of the voxels, corners deformed onto the shape. Faces
/// left on the grid (flat, same shift, same occlusion) are merged into rectangles, the
/// others emitted one by one; then the level is simplified. `scale`: finest voxels per
/// voxel.
pub fn mesh(m: &Model, shape: &dyn Shape, scale: u16, verts: &mut Vec<SVertex>, idx: &mut Vec<u32>) -> MeshRange {
    let first_index = idx.len() as u32;
    let vertex_offset = verts.len() as i32;
    let base = verts.len();
    let d = [m.dims[0] as i64, m.dims[1] as i64, m.dims[2] as i64];
    let cd = [d[0] + 1, d[1] + 1, d[2] + 1];
    let ckey = |c: [i64; 3]| (c[0] + cd[0] * (c[1] + cd[1] * c[2])) as u64;
    let visible = |c: [i64; 3], n: usize, s: i64| {
        let mut o = c;
        o[n] += s;
        m.solid(c[0], c[1], c[2]) && !m.solid(o[0], o[1], o[2])
    };
    // Corner (ca, cb) ∈ {0,1}² of the face of voxel c in direction (n, s, a, b).
    let face_corner = |c: [i64; 3], n: usize, s: i64, a: usize, b: usize, ca: i64, cb: i64| {
        let mut q = c;
        if s > 0 {
            q[n] += 1;
        }
        q[a] += ca;
        q[b] += cb;
        q
    };

    // 1. Corners of the visible faces.
    let mut keys: Vec<u64> = par_map(d[2] as usize, |z| {
        let mut out = Vec::new();
        for y in 0..d[1] {
            for x in 0..d[0] {
                let c = [x, y, z as i64];
                if !m.solid(c[0], c[1], c[2]) {
                    continue;
                }
                for &(n, s, a, b) in &DIRS {
                    if visible(c, n, s) {
                        for (ca, cb) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
                            out.push(ckey(face_corner(c, n, s, a, b, ca, cb)));
                        }
                    }
                }
            }
        }
        out
    })
    .concat();
    keys.sort_unstable();
    keys.dedup();

    // 2. Deform them (voxel rule: bounds from the solid voxels around each corner).
    let corners = par_map(keys.len(), |i| {
        let k = keys[i] as i64;
        let c = [k % cd[0], (k / cd[0]) % cd[1], k / (cd[0] * cd[1])];
        let mut lo = DVec3::splat(-1e9);
        let mut hi = DVec3::splat(1e9);
        for o in 0..8 {
            let v = [c[0] - 1 + (o & 1), c[1] - 1 + ((o >> 1) & 1), c[2] - 1 + (o >> 2)];
            if !m.solid(v[0], v[1], v[2]) {
                continue;
            }
            for a in 0..3 {
                // Voxel centre relative to the corner: ±0.5 voxel.
                let centre = (v[a] - c[a]) as f64 + 0.5;
                lo[a] = lo[a].max(centre - VOXEL_REACH);
                hi[a] = hi[a].min(centre + VOXEL_REACH);
            }
        }
        deform(shape, m.corner_pos(c), m.voxel, lo * m.voxel, hi * m.voxel)
    });
    let corner = |c: [i64; 3]| corners[keys.binary_search(&ckey(c)).unwrap()];

    let fine = m.voxel / scale as f64;
    let enc = |p: DVec3| {
        let q = |a: usize| (((p[a] - m.origin[a]) / fine + MARGIN) * SUB).round().clamp(0.0, 65535.0) as u16;
        [q(0), q(1), q(2)]
    };
    let mut emit = |p: [DVec3; 4], nrm: [DVec3; 4], ao: [u8; 4]| {
        let vi = (verts.len() - base) as u32;
        for i in 0..4 {
            let e = enc(p[i]);
            verts.push(SVertex { pos: [e[0], e[1], e[2], oct_u8(nrm[i])], attr: [ao[i], 0, 0, 0] });
        }
        // Split along the brighter diagonal (no occlusion anisotropy).
        if ao[0] as u32 + ao[2] as u32 >= ao[1] as u32 + ao[3] as u32 {
            idx.extend_from_slice(&[vi, vi + 1, vi + 2, vi, vi + 2, vi + 3]);
        } else {
            idx.extend_from_slice(&[vi + 1, vi + 2, vi + 3, vi + 1, vi + 3, vi]);
        }
    };

    // 3. Faces, per direction and slice. Deformed faces wait for their normals: across
    // a sharp edge a corner takes the face normal, shared by the faces on the same side
    // (clusters of similar normals per corner) so that the mesh stays connected there.
    let mut sharp: rustc_hash::FxHashMap<u64, Vec<(DVec3, DVec3)>> = Default::default();
    // Deformed faces: positions, smooth normal or sharp (corner key, cluster), occlusion.
    let mut deformed: Vec<([DVec3; 4], [Result<DVec3, (u64, usize)>; 4], [u8; 4])> = Vec::new();
    let mut shifts: rustc_hash::FxHashMap<[i64; 3], u64> = Default::default();
    for &(n, s, a, b) in &DIRS {
        let axis = {
            let mut v = DVec3::ZERO;
            v[n] = s as f64;
            v
        };
        let (na, nb) = (d[a] as usize, d[b] as usize);
        // Greedy key of a face left on the grid: material, 4 occlusions, shift id.
        let mut mask = vec![0u64; na * nb];
        for k in 0..d[n] {
            mask.iter_mut().for_each(|v| *v = 0);
            let mut any = false;
            for jb in 0..d[b] {
                for ja in 0..d[a] {
                    let mut c = [0i64; 3];
                    c[n] = k;
                    c[a] = ja;
                    c[b] = jb;
                    if !visible(c, n, s) {
                        continue;
                    }
                    let cs = [(0, 0), (1, 0), (1, 1), (0, 1)].map(|(ca, cb)| face_corner(c, n, s, a, b, ca, cb));
                    let info = cs.map(corner);
                    let p = [0, 1, 2, 3].map(|i| m.corner_pos(cs[i]) + info[i].disp);
                    let ng = (p[2] - p[0]).cross(p[3] - p[1]).try_normalize().unwrap_or(axis);
                    // Smooth normal from the shape, except across a sharp edge.
                    let nrm = info.map(|ci| if ci.n.dot(ng) > 0.8 { ci.n } else { ng });
                    let smooth = info.map(|ci| ci.n.dot(ng) > 0.8);
                    let flat = info.iter().all(|ci| (ci.disp - info[0].disp).length_squared() < 1e-10)
                        && nrm.iter().all(|v| v.dot(axis) > 0.99999);
                    let ao = info.map(|ci| ci.ao);
                    if !flat {
                        let n = [0, 1, 2, 3].map(|i| {
                            if smooth[i] {
                                return Ok(info[i].n);
                            }
                            let k = ckey(cs[i]);
                            let cl = sharp.entry(k).or_default();
                            let j = match cl.iter().position(|(first, _)| first.dot(ng) > 0.9) {
                                Some(j) => j,
                                None => {
                                    cl.push((ng, DVec3::ZERO));
                                    cl.len() - 1
                                }
                            };
                            cl[j].1 += ng;
                            Err((k, j))
                        });
                        deformed.push((p, n, ao));
                        continue;
                    }
                    let q = info[0].disp / m.voxel * 1e4;
                    let qk = [q.x.round() as i64, q.y.round() as i64, q.z.round() as i64];
                    let next = shifts.len() as u64;
                    let shift = *shifts.entry(qk).or_insert(next);
                    let mut key = 1 << 63 | shift << 16;
                    for (ci, &o) in ao.iter().enumerate() {
                        key |= (o as u64) << (8 + 2 * ci);
                    }
                    mask[ja as usize + na * jb as usize] = key;
                    any = true;
                }
            }
            if !any {
                continue;
            }
            for jb in 0..nb {
                let mut ja = 0;
                while ja < na {
                    let key = mask[ja + na * jb];
                    if key == 0 {
                        ja += 1;
                        continue;
                    }
                    let mut w = 1;
                    while ja + w < na && mask[ja + w + na * jb] == key {
                        w += 1;
                    }
                    let mut h = 1;
                    'grow: while jb + h < nb {
                        for x in ja..ja + w {
                            if mask[x + na * (jb + h)] != key {
                                break 'grow;
                            }
                        }
                        h += 1;
                    }
                    for y in jb..jb + h {
                        mask[ja + na * y..ja + w + na * y].iter_mut().for_each(|v| *v = 0);
                    }
                    let mut c0 = [0i64; 3];
                    c0[n] = k;
                    c0[a] = ja as i64;
                    c0[b] = jb as i64;
                    let cs = [(0, 0), (w, 0), (w, h), (0, h)].map(|(ca, cb)| face_corner(c0, n, s, a, b, ca as i64, cb as i64));
                    let disp = corner(cs[0]).disp;
                    let p = cs.map(|c| m.corner_pos(c) + disp);
                    let ao = [0, 1, 2, 3].map(|ci| ((key >> (8 + 2 * ci)) & 3) as u8);
                    emit(p, [axis; 4], ao);
                    ja += w;
                }
            }
        }
    }
    for (p, n, ao) in deformed {
        let nrm = n.map(|v| match v {
            Ok(v) => v,
            Err((k, j)) => {
                let v = sharp[&k][j].1.normalize_or(DVec3::Z);
                // Snap onto an axis when (nearly) flat, to meet the greedy rectangles.
                let r = v.abs();
                if r.max_element() > 0.99999 { v.round() } else { v }
            }
        });
        emit(p, nrm, ao);
    }
    simplify(verts, idx, base, first_index as usize, scale);
    MeshRange { first_index, index_count: idx.len() as u32 - first_index, vertex_offset }
}

/// Geometric error allowed when simplifying a level, in voxels of that level.
pub const SIMPLIFY_ERROR: f64 = 0.08;

fn oct_decode(e: u16) -> [f32; 3] {
    let f = |v: u16| (v & 255) as f32 / 255.0 * 2.0 - 1.0;
    let (mut x, mut y) = (f(e), f(e >> 8));
    let z = 1.0 - x.abs() - y.abs();
    let t = (-z).max(0.0);
    x += if x >= 0.0 { -t } else { t };
    y += if y >= 0.0 { -t } else { t };
    let l = (x * x + y * y + z * z).sqrt();
    [x / l, y / l, z / l]
}

/// Simplify one level in place (`verts[base..]`, `idx[first..]`, indices relative to
/// `base`): weld identical vertices, then collapse edges whose removal moves the surface
/// by less than `SIMPLIFY_ERROR` voxels of the level (aligned points along straight
/// edges, flat or ruled patches split into many quads, slopes made of voxel steps).
/// Normals and occlusion weigh in the error; sharp edges stay seams.
fn simplify(verts: &mut Vec<SVertex>, idx: &mut Vec<u32>, base: usize, first: usize, scale: u16) {
    if idx.len() == first {
        return;
    }
    // Weld: the mesher emits 4 private vertices per quad.
    let mut map: rustc_hash::FxHashMap<([u16; 4], u8), u32> = Default::default();
    let mut welded: Vec<SVertex> = Vec::new();
    let remap: Vec<u32> = verts[base..]
        .iter()
        .map(|v| {
            *map.entry((v.pos, v.attr[0])).or_insert_with(|| {
                welded.push(*v);
                welded.len() as u32 - 1
            })
        })
        .collect();
    let tris: Vec<u32> = idx[first..].iter().map(|&i| remap[i as usize]).collect();

    // Positions in 1/SUB finest voxels; the error is absolute, in those units.
    let pos: Vec<[f32; 3]> = welded.iter().map(|v| [v.pos[0] as f32, v.pos[1] as f32, v.pos[2] as f32]).collect();
    let err = (SIMPLIFY_ERROR * SUB * scale as f64) as f32;
    // Attributes: normal (3), occlusion (1). The normals do not weigh in: the position
    // error bounds the shape, and the surviving vertices keep the shape's own normals,
    // so smooth shading follows (sharp edges stay seams). Occlusion: two steps = `err`.
    let attrs: Vec<f32> = welded
        .iter()
        .flat_map(|v| {
            let n = oct_decode(v.pos[3]);
            [n[0], n[1], n[2], v.attr[0] as f32]
        })
        .collect();
    let weights = [0.0, 0.0, 0.0, err / 2.0];
    let adapter = meshopt::VertexDataAdapter::new(meshopt::typed_to_bytes(&pos), 12, 0).unwrap();
    let locks = vec![false; welded.len()];
    let simple = meshopt::simplify_with_attributes_and_locks(
        &tris,
        &adapter,
        &attrs,
        &weights,
        4 * 4,
        &locks,
        0,
        err,
        meshopt::SimplifyOptions::ErrorAbsolute,
        None,
    );
    let mut simple = meshopt::optimize_vertex_cache(&simple, welded.len());
    let compact = meshopt::optimize_vertex_fetch(&mut simple, &welded);
    verts.truncate(base);
    verts.extend_from_slice(&compact);
    idx.truncate(first);
    idx.extend_from_slice(&simple);
}

/// Materials of every level for the fragment shader (`shaders/structure.frag`, std430):
/// per level `uvec4(dims, byte offset)`, then `vec4(origin, finest voxel)`, then the
/// material bytes of all levels (x fastest, then y, then z), packed 4 per u32.
fn pack_materials(models: &[Model], voxel: f64, origin: [f64; 3]) -> Vec<u32> {
    let mut head = Vec::with_capacity(4 * LODS + 4);
    let mut bytes: Vec<u8> = Vec::new();
    for m in models {
        head.extend([m.dims[0] as u32, m.dims[1] as u32, m.dims[2] as u32, bytes.len() as u32]);
        bytes.extend_from_slice(&m.data);
    }
    head.extend([origin[0] as f32, origin[1] as f32, origin[2] as f32, voxel as f32].map(f32::to_bits));
    bytes.resize(bytes.len().next_multiple_of(4), 0);
    head.extend(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
    head
}

/// All levels of a structure meshed into shared buffers.
pub struct Meshes {
    pub verts: Vec<SVertex>,
    pub idx: Vec<u32>,
    pub lods: [MeshRange; LODS],
    /// Voxel materials of every level (`pack_materials`).
    pub materials: Vec<u32>,
    /// Finest voxel (m).
    pub voxel: f64,
    /// Decoding of vertex positions: model position = pos × pos_scale + pos_origin.
    pub pos_origin: [f64; 3],
    pub pos_scale: f64,
    /// Bounding sphere around the anchor: centre height (m) and radius (m).
    pub bound_z: f64,
    pub bound_r: f64,
}

impl Meshes {
    /// Geometry of each level in bytes: vertices (12 B) and indices (4 B).
    pub fn lod_bytes(&self) -> [u64; LODS] {
        std::array::from_fn(|l| {
            let r = self.lods[l];
            let end = if l + 1 < LODS { self.lods[l + 1].vertex_offset as usize } else { self.verts.len() };
            ((end - r.vertex_offset as usize) * size_of::<SVertex>() + r.index_count as usize * 4) as u64
        })
    }

    /// Download size of each level: vertices and indices with meshoptimizer's codec
    /// (`encodeVertexBuffer`, `encodeIndexBuffer`), no general-purpose compression on top.
    pub fn lod_download_bytes(&self) -> [u64; LODS] {
        std::array::from_fn(|l| {
            let r = self.lods[l];
            let end = if l + 1 < LODS { self.lods[l + 1].vertex_offset as usize } else { self.verts.len() };
            let v = &self.verts[r.vertex_offset as usize..end];
            let i = &self.idx[r.first_index as usize..(r.first_index + r.index_count) as usize];
            (meshopt::encode_vertex_buffer(v).unwrap().len() + meshopt::encode_index_buffer(i, v.len()).unwrap().len()) as u64
        })
    }
}

/// Voxelise and mesh every level of a shape: level l has voxels 2^l × `voxel`, over
/// the box `dims` (finest voxels) from `origin`.
pub fn build_meshes(shape: &dyn Shape, dims: [usize; 3], voxel: f64, origin: [f64; 3]) -> Meshes {
    let mut verts = Vec::new();
    let mut idx = Vec::new();
    let mut lods = [MeshRange::default(); LODS];
    let mut models = Vec::with_capacity(LODS);
    for (l, range) in lods.iter_mut().enumerate() {
        let s = 1usize << l;
        let model = Model::voxelize(shape, dims.map(|d| d.div_ceil(s)), voxel * s as f64, origin, l);
        *range = mesh(&model, shape, s as u16, &mut verts, &mut idx);
        models.push(model);
    }
    let materials = pack_materials(&models, voxel, origin);
    let pos_scale = voxel / SUB;
    let pos_origin = origin.map(|o| o - MARGIN * voxel);
    let bound_z = origin[2] + dims[2] as f64 * voxel * 0.5;
    let bound_r = verts
        .iter()
        .map(|v| {
            let p = |a: usize| v.pos[a] as f64 * pos_scale + pos_origin[a];
            (p(0) * p(0) + p(1) * p(1) + (p(2) - bound_z).powi(2)).sqrt()
        })
        .fold(0.0, f64::max);
    Meshes { verts, idx, lods, materials, voxel, pos_origin, pos_scale, bound_z, bound_r }
}

// --- Distance-field toolbox ----------------------------------------------------------

/// Outside distance to the interval [lo, hi] (negative inside).
fn seg(v: f64, lo: f64, hi: f64) -> f64 {
    (lo - v).max(v - hi)
}

/// Extrusion of a 2D section (distance `d2`) between heights z0 and z1.
fn extrude(d2: f64, z: f64, z0: f64, z1: f64) -> f64 {
    let dz = seg(z, z0, z1);
    d2.max(dz).min(0.0) + d2.max(0.0).hypot(dz.max(0.0))
}

/// Same, with edges rounded by `r`.
fn extrude_round(d2: f64, z: f64, z0: f64, z1: f64, r: f64) -> f64 {
    extrude(d2 + r, z, z0 + r, z1 - r) - r
}

/// Square of half-side `half` with corners rounded by `r`.
fn round_rect(x: f64, y: f64, half: f64, r: f64) -> f64 {
    let (qx, qy) = (x.abs() - half + r, y.abs() - half + r);
    qx.max(qy).min(0.0) + qx.max(0.0).hypot(qy.max(0.0)) - r
}

/// 2D rectangle (half sizes hx, hy) with corners rounded by `r`.
fn round_box2(x: f64, y: f64, hx: f64, hy: f64, r: f64) -> f64 {
    let (qx, qy) = (x.abs() - hx + r, y.abs() - hy + r);
    qx.max(qy).min(0.0) + qx.max(0.0).hypot(qy.max(0.0)) - r
}

fn capsule(p: DVec3, a: DVec3, b: DVec3, r: f64) -> f64 {
    let (pa, ba) = (p - a, b - a);
    let h = (pa.dot(ba) / ba.length_squared()).clamp(0.0, 1.0);
    (pa - ba * h).length() - r
}

fn torus(rc: f64, dz: f64, big: f64, r: f64) -> f64 {
    (rc - big).hypot(dz) - r
}

/// Vertical frustum: radius r0 at z0 to r1 at z1 (`rc`: distance to the axis).
fn cone(rc: f64, z: f64, z0: f64, r0: f64, z1: f64, r1: f64) -> f64 {
    let k = (r1 - r0) / (z1 - z0);
    let r = r0 + k * (z - z0).clamp(0.0, z1 - z0);
    ((rc - r) / (1.0 + k * k).sqrt()).max(seg(z, z0, z1))
}

/// Ellipsoid (approximate distance), radii `r`.
fn ellipsoid(p: DVec3, r: DVec3) -> f64 {
    let k0 = (p / r).length();
    let k1 = (p / (r * r)).length();
    k0 * (k0 - 1.0) / k1.max(1e-9)
}

/// Union keeping the material of the nearest (deepest) part, computed only when asked.
struct Union {
    d: f64,
    m: u8,
    want: bool,
}

impl Union {
    #[inline(always)]
    fn add(&mut self, d: f64, m: impl FnOnce() -> u8) {
        if d < self.d {
            self.d = d;
            if self.want {
                self.m = m();
            }
        }
    }
    /// Carve a hole (distance `h` to the hole), lined with material `m`.
    #[inline(always)]
    fn carve(&mut self, h: f64, m: impl FnOnce() -> u8) {
        if -h > self.d {
            self.d = -h;
            if self.want {
                self.m = m();
            }
        }
    }
}

// --- The sci-fi tower ------------------------------------------------------------

fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

/// Uniform in [0, 1) from three integers.
fn rnd(a: i32, b: i32, c: i32) -> f64 {
    hash(a as u32 ^ hash(b as u32 ^ hash(c as u32 ^ 0x9e37_79b9))) as f64 / 4_294_967_296.0
}

/// Window glass of one bay: lit warm, lit cool, or dark.
fn window(a: i32, b: i32, c: i32) -> u8 {
    let r = rnd(a, b, c);
    if r < 0.28 {
        WINDOW_LIT
    } else if r < 0.38 {
        WINDOW_COOL
    } else {
        GLASS
    }
}

const DECK: f64 = 14.0;
const STOREY: f64 = 3.5;
const PYLON: f64 = 21.0;
/// Heights of the sky bridges, the landing rings and the balconies.
const BRIDGES: [f64; 3] = [60.0, 132.0, 206.0];
const RINGS: [f64; 2] = [112.0, 190.0];
const BALCONIES: [f64; 2] = [90.0, 160.0];

/// Half-width of the core: a continuous taper, then a cylinder at the top.
fn core_w(z: f64) -> f64 {
    if z < 250.0 { 16.0 - 7.0 * (z - DECK) / (250.0 - DECK) } else { 9.0 - (z - 250.0) / 54.0 }
}

/// Corner rounding of the core: a rounded square that turns into a circle at the top.
fn core_round(z: f64) -> f64 {
    let t = ((z - 244.0) / 12.0).clamp(0.0, 1.0);
    core_w(z) * (0.42 + 0.58 * t * t * (3.0 - 2.0 * t))
}

/// Distance from the axis to the rounded corner of the core, along a diagonal.
fn core_corner(z: f64) -> f64 {
    let (w, r) = (core_w(z), core_round(z));
    (w - r) * 2f64.sqrt() + r
}

fn smoothstep(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The first structure: a 350 m sci-fi tower.
pub struct Tower;

impl Tower {
    /// Box of the model: 160 × 160 × 760 voxels of 50 cm (30 m of foundation below the
    /// anchor).
    pub const DIMS: [usize; 3] = [160, 160, 760];
    pub const VOXEL: f64 = 0.5;
    pub const ORIGIN: [f64; 3] = [-40.0, -40.0, -30.0];

    fn eval(&self, p: DVec3, want: bool) -> (f64, u8) {
        let (x, y, z) = (p.x, p.y, p.z);
        let rc = x.hypot(y);
        let (ax, ay) = (x.abs(), y.abs());
        let (t, m) = (ax.min(ay), ax.max(ay));
        let ang = y.atan2(x);
        let side = if ax > ay { (x > 0.0) as i32 } else { 2 + (y > 0.0) as i32 };
        let mut u = Union { d: f64::INFINITY, m: EMPTY, want };

        // --- Podium: stone drum, sloped shopfront skirt, gold cornice, banded upper
        // storey, a deck with a rounded rim; sloped buttress fins; vaulted entrances.
        if z < 22.0 {
            u.add(extrude_round(rc - 34.0, z, -30.0, 1.2, 0.4), || STONE);
            u.add(cone(rc, z, 0.6, 35.5, 6.2, 33.0), || {
                let col = (ang * 33.0).rem_euclid(3.0);
                if !(1.5..4.6).contains(&z) || col < 0.75 {
                    CONCRETE
                } else if col < 1.25 {
                    DARK_METAL
                } else {
                    WINDOW_LIT
                }
            });
            u.add(torus(rc, z - 6.6, 33.4, 0.7), || GOLD);
            u.add(extrude_round(rc - 31.8, z, 6.0, 13.2, 0.5), || {
                if (ang * 32.0).rem_euclid(6.0) < 0.5 {
                    STRIP_CYAN
                } else if (z - 7.0).rem_euclid(1.0) < 0.5 {
                    PANEL
                } else {
                    DARK_METAL
                }
            });
            u.add(extrude_round(rc - 33.0, z, 12.8, 14.0, 0.5), || if rc > 32.3 { GOLD } else { DARK_METAL });
            // Buttresses: thin sloped fins between the entrances and the pylons.
            for k in 0..8 {
                let a = PI / 8.0 + k as f64 * PI / 4.0;
                let (ca, sa) = (a.cos(), a.sin());
                let rad = x * ca + y * sa;
                let lat = -x * sa + y * ca;
                let slope = rad - (39.0 - z * 0.55);
                let d = (lat.abs() - 0.35).max(slope * 0.88).max(29.0 - rad).max(seg(z, -2.0, 12.5));
                u.add(d, || if slope > -0.6 && z > 1.0 { LAMP } else { CONCRETE });
            }
            // Rooftop units on the deck: rounded boxes on a 2 m grid.
            let (cx, cy) = ((x / 2.0).floor(), (y / 2.0).floor());
            let pylon = (ax - PYLON).hypot(ay - PYLON) < 6.5;
            if rc < 30.0 && core_corner(DECK) < rc && !pylon && rnd(cx as i32, cy as i32, 99) < 0.15 {
                let (lx, ly) = (x - (cx + 1.0) * 2.0, y - (cy + 1.0) * 2.0);
                let d2 = round_box2(lx, ly, 0.6, 0.45, 0.2);
                u.add(extrude_round(d2, z, 13.5, 14.9, 0.2), || GRILLE);
            }
            // Entrances: vaults along the four axes.
            if m > 26.0 {
                let vault = t.hypot((z - 1.0).max(0.0)) - 4.0;
                let h = vault.max(27.5 - m).max(-z - 0.5);
                u.carve(h, || if m < 28.2 { WINDOW_COOL } else if z > 3.6 { LAMP } else { CONCRETE });
            }
        }

        // --- Core: a rounded square tapering all the way up (a slope, no setbacks),
        // round at the top; spandrel ledges, recessed glowing grooves at the corners,
        // thin fins down the middle of each facade.
        if (DECK - 1.0..305.0).contains(&z) {
            let (w, r) = (core_w(z), core_round(z));
            let fz = (z - DECK).rem_euclid(STOREY);
            let ledge = 0.22 * smoothstep(0.0, 0.25, fz) * (1.0 - smoothstep(0.85, 1.1, fz));
            let d2 = round_rect(x, y, w, r) - ledge;
            u.add(extrude(d2, z, DECK - 1.0, 304.0) * 0.97, || {
                let floor = ((z - DECK) / STOREY) as i32;
                if fz < 1.0 {
                    return PANEL;
                }
                let col = ang * w;
                if col.rem_euclid(1.5) < 0.5 {
                    DARK_METAL
                } else {
                    window(side, floor, (col / 1.5).floor() as i32)
                }
            });
            if z < 246.0 {
                let diag = (ax - ay).abs() * S2;
                let along = (ax + ay) * S2;
                let groove = diag.hypot(along - core_corner(z)) - 0.6;
                u.carve(groove, || STRIP_CYAN);
                let fin = round_box2(t, m - (w + 0.7), 0.2, 1.7, 0.19);
                u.add(fin, || if m > w + 2.0 { STRIP_CYAN } else { DARK_METAL });
            }
            // Balconies: a rounded slab ring with a rail on thin posts.
            for zb in BALCONIES {
                if (zb - 1.0..zb + 3.0).contains(&z) {
                    let (wb, rb) = (core_w(zb), core_round(zb));
                    let ring = round_rect(x, y, wb + 1.6, rb + 1.6);
                    u.add(extrude_round(ring, z, zb, zb + 0.6, 0.25), || if ring > -0.5 { GOLD } else { DARK_METAL });
                    u.add(ring.hypot(z - (zb + 1.9)) - 0.2, || LAMP);
                    let post = (ang * (wb + 1.6)).rem_euclid(2.5) - 1.25;
                    u.add(post.hypot(ring).max(seg(z, zb, zb + 1.9)) - 0.2, || DARK_METAL);
                }
            }
        }

        // --- Four pylons: tapered cylinders with torus collars, slit windows and an
        // outward light strip; cone caps, thin antenna rods, masts and beacons.
        if z > DECK - 1.0 && z < 264.0 && (ax - PYLON).abs() < 7.0 && (ay - PYLON).abs() < 7.0 {
            let (sx, sy) = (x.signum(), y.signum());
            let (lx, ly) = (x - sx * PYLON, y - sy * PYLON);
            let rl = lx.hypot(ly);
            let id = (sx > 0.0) as i32 + 2 * (sy > 0.0) as i32;
            let pa = ly.atan2(lx);
            u.add(cone(rl, z, DECK - 1.0, 4.5, 230.0, 3.5), || {
                let out = (lx * sx + ly * sy) * S2 / rl.max(1e-6);
                if out > 0.985 {
                    return STRIP_CYAN;
                }
                let fz = (z - DECK).rem_euclid(STOREY);
                let a = pa / TAU * 24.0;
                if fz > 1.0 && a.rem_euclid(1.0) > 0.3 {
                    window(id, ((z - DECK) / STOREY) as i32, a.floor() as i32)
                } else {
                    PANEL
                }
            });
            let k = ((z - DECK - 0.5) / 24.0).round().clamp(0.0, 8.0);
            let zc = DECK + 0.5 + 24.0 * k;
            let rcol = 4.5 - (zc - DECK) / 216.0 + 0.4;
            u.add(torus(rl, z - zc, rcol, 0.55), || if (pa / TAU * 32.0).rem_euclid(1.0) < 0.25 { LAMP } else { GOLD });
            u.add(cone(rl, z, 229.0, 3.7, 250.0, 0.3), || if (z - 230.0).rem_euclid(3.0) < 0.5 { GOLD } else { DARK_METAL });
            let (px, py) = (sx * PYLON, sy * PYLON);
            u.add(capsule(p, DVec3::new(px, py, 246.0), DVec3::new(px, py, 262.0), 0.22), || GRILLE);
            for j in 0..3 {
                let a = j as f64 * TAU / 3.0 + 0.5;
                let (qx, qy) = (px + 1.6 * a.cos(), py + 1.6 * a.sin());
                u.add(capsule(p, DVec3::new(qx, qy, 232.0), DVec3::new(qx, qy, 252.0 + 2.0 * j as f64), 0.2), || DARK_METAL);
            }
            u.add((p - DVec3::new(px, py, 262.6)).length() - 0.6, || BEACON);
        }

        // --- Thin X braces between neighbouring pylons, two bands.
        for (z0, z1) in [(30.0, 54.0), (150.0, 174.0)] {
            if (z0 - 1.0..z1 + 1.0).contains(&z) && m > PYLON - 1.5 && m < PYLON + 1.5 {
                for s in [1.0, -1.0] {
                    let (a0, a1) = if ax > ay {
                        let sx = x.signum() * PYLON;
                        (DVec3::new(sx, -PYLON * s, z0), DVec3::new(sx, PYLON * s, z1))
                    } else {
                        let sy = y.signum() * PYLON;
                        (DVec3::new(-PYLON * s, sy, z0), DVec3::new(PYLON * s, sy, z1))
                    };
                    u.add(capsule(p, a0, a1, 0.22), || DARK_METAL);
                }
            }
        }

        // --- Sky bridges: glazed tubes from the core to each pylon.
        for zb in BRIDGES {
            let zc = zb + 1.75;
            if (z - zc).abs() > 3.0 {
                continue;
            }
            let lat = (ax - ay).abs() * S2;
            let along = (ax + ay) * S2;
            let tube = lat.hypot(z - zc).max(0.0) - 1.6;
            let d = tube.max(seg(along, 6.0, PYLON * 2f64.sqrt()));
            u.add(d, || {
                let dz = z - zc;
                if dz < -1.15 {
                    if lat < 0.3 { STRIP_CYAN } else { DARK_METAL }
                } else if dz > 1.15 {
                    GOLD
                } else if along.rem_euclid(2.0) < 0.5 {
                    DARK_METAL
                } else {
                    WINDOW_COOL
                }
            });
        }

        // --- Landing rings: round-rimmed discs with markings and lamps, held by thin
        // slanted braces.
        for zr in RINGS {
            if !(zr - 11.0..zr + 2.0).contains(&z) || rc > 31.0 {
                continue;
            }
            let rin = core_w(zr) - 1.0;
            let disc = round_box2(rc - (rin + 30.0) * 0.5, z - (zr + 0.5), (30.0 - rin) * 0.5, 0.5, 0.45);
            u.add(disc, || {
                if rc > 29.3 {
                    if (ang / TAU * 90.0).rem_euclid(1.0) < 0.3 { LAMP } else { GOLD }
                } else if (rc - 25.0).abs() < 0.5 || ((rc - 20.0).abs() < 0.5 && (ang / TAU * 24.0).rem_euclid(1.0) < 0.5) {
                    PAD
                } else {
                    DARK_METAL
                }
            });
            let k = ((ang - PI / 8.0) / (PI / 4.0)).round();
            let a = PI / 8.0 + k * PI / 4.0;
            let (ca, sa) = (a.cos(), a.sin());
            let r0 = core_w(zr - 10.0) - 0.5;
            let brace = capsule(p, DVec3::new(ca * r0, sa * r0, zr - 10.0), DVec3::new(ca * 28.0, sa * 28.0, zr), 0.25);
            u.add(brace, || DARK_METAL);
        }

        // --- Crown: halo with spokes, four curved blades, a gold cap, a glowing dome
        // lantern, a needle with collars and a beacon.
        if z > 266.0 {
            u.add(torus(rc, z - 292.0, 13.0, 0.9), || if (ang / TAU * 48.0).rem_euclid(1.0) < 0.25 { LAMP } else { GOLD });
            if (z - 292.0).abs() < 1.0 {
                let diag = (ax - ay).abs() * S2;
                u.add(diag.hypot(z - 292.0).max(rc - 13.0) - 0.3, || DARK_METAL);
            }
            let s = ((z - 268.0) / 50.0).clamp(0.0, 1.0);
            let reach = (8.5 + 6.0 * (PI * s).sin()) * (1.0 - s * s * s);
            let blade = (t - 0.25).max((m - reach) * 0.8).max(seg(z, 268.0, 318.0));
            u.add(blade, || if m > reach - 0.6 { STRIP_CYAN } else { DARK_METAL });
            u.add(extrude_round(rc - 8.6, z, 304.0, 306.2, 0.8), || GOLD);
            let dome = ellipsoid(p - DVec3::new(0.0, 0.0, 305.5), DVec3::new(7.0, 7.0, 12.5)).max(305.5 - z);
            u.add(dome, || {
                let rib = (ang / TAU * 16.0).rem_euclid(1.0) < 0.18 || (z - 306.0).rem_euclid(3.0) < 0.5;
                if rib { DARK_METAL } else { WINDOW_COOL }
            });
            u.add(cone(rc, z, 315.0, 1.4, 346.0, 0.2), || if (z - 318.0).rem_euclid(4.0) < 0.5 { STRIP_CYAN } else { DARK_METAL });
            for (i, zd) in [324.0, 332.0, 340.0].into_iter().enumerate() {
                u.add(torus(rc, z - zd, 1.5 - 0.3 * i as f64, 0.3), || GOLD);
            }
            u.add((p - DVec3::new(0.0, 0.0, 347.0)).length() - 0.7, || BEACON);
        }
        (u.d, u.m)
    }
}

impl Shape for Tower {
    fn sdf(&self, p: DVec3) -> f64 {
        self.eval(p, false).0
    }
    fn material(&self, p: DVec3) -> u8 {
        self.eval(p, true).1
    }
}

/// The tower, meshed at every level.
pub fn sci_fi_tower() -> Meshes {
    build_meshes(&Tower, Tower::DIMS, Tower::VOXEL, Tower::ORIGIN)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tower_has_all_parts() {
        let m = Model::voxelize(&Tower, Tower::DIMS, Tower::VOXEL, Tower::ORIGIN, 0);
        let mut count = [0usize; MATERIALS];
        for &v in &m.data {
            count[v as usize] += 1;
        }
        for mat in 1..MATERIALS {
            assert!(count[mat] > 0, "material {mat} unused");
        }
        // Beacon on top of the spire, foundation at the bottom.
        let top = (0..m.dims[2]).rev().find(|&z| m.get(80, 80, z as i64) != EMPTY).unwrap();
        assert_eq!(m.get(80, 80, top as i64), BEACON);
        assert_eq!(m.get(80, 80, 0), STONE);
    }

    /// Every corner obeys the voxel rule: within 1.5 voxels of the centre of each solid
    /// voxel around it.
    #[test]
    fn corners_obey_the_voxel_rule() {
        struct Ball;
        impl Shape for Ball {
            fn sdf(&self, p: DVec3) -> f64 {
                p.length() - 2.3
            }
            fn material(&self, _: DVec3) -> u8 {
                CONCRETE
            }
        }
        let m = Model::voxelize(&Ball, [12, 12, 12], 0.5, [-3.0; 3], 0);
        let (mut v, mut i) = (vec![], vec![]);
        mesh(&m, &Ball, 1, &mut v, &mut i);
        let dec = |s: &SVertex| DVec3::from_array([0, 1, 2].map(|a| s.pos[a] as f64 / SUB - MARGIN)) * 0.5 + DVec3::splat(-3.0);
        // Round: every vertex lies on the sphere (within the position quantum).
        for s in &v {
            assert!((dec(s).length() - 2.3).abs() < 0.02, "{}", dec(s).length());
        }
        // No vertex farther than 2 voxels from a lattice corner (the most a corner of a
        // lone voxel side may travel).
        for s in &v {
            let p = (dec(s) - DVec3::splat(-3.0)) / 0.5;
            let rest = p.round();
            assert!((p - rest).abs().max_element() <= 2.0 + 1e-6);
        }
    }

    #[test]
    fn thin_bar_is_thinner_than_a_voxel() {
        struct Bar;
        impl Shape for Bar {
            fn sdf(&self, p: DVec3) -> f64 {
                capsule(p, DVec3::new(-2.0, -1.3, -1.7), DVec3::new(2.1, 1.6, 1.9), 0.2)
            }
            fn material(&self, _: DVec3) -> u8 {
                DARK_METAL
            }
        }
        let m = Model::voxelize(&Bar, [12, 12, 12], 0.5, [-3.0; 3], 0);
        let (mut v, mut i) = (vec![], vec![]);
        mesh(&m, &Bar, 1, &mut v, &mut i);
        assert!(!v.is_empty());
        let dec = |s: &SVertex| DVec3::from_array([0, 1, 2].map(|a| s.pos[a] as f64 / SUB - MARGIN)) * 0.5 + DVec3::splat(-3.0);
        let off = v.iter().map(|s| Bar.sdf(dec(s)).abs()).fold(0.0, f64::max);
        assert!(off < 0.03, "vertex {off} m off the bar");
    }

    #[test]
    fn flat_box_stays_greedy() {
        struct Block;
        impl Shape for Block {
            fn sdf(&self, p: DVec3) -> f64 {
                let q = p.abs() - DVec3::splat(1.0);
                q.max(DVec3::ZERO).length() + q.max_element().min(0.0)
            }
            fn material(&self, _: DVec3) -> u8 {
                CONCRETE
            }
        }
        let m = Model::voxelize(&Block, [8, 8, 8], 0.5, [-2.0; 3], 0);
        let (mut v, mut i) = (vec![], vec![]);
        let r = mesh(&m, &Block, 1, &mut v, &mut i);
        // Sharp box on the grid: 6 merged faces, occlusion aside.
        assert!(r.index_count <= 6 * 6 * 4, "{}", r.index_count);
    }

    #[test]
    fn levels_shrink() {
        let meshes = sci_fi_tower();
        for (l, r) in meshes.lods.iter().enumerate() {
            println!("lod {l}: {} triangles", r.index_count / 3);
        }
        for w in meshes.lods.windows(2) {
            assert!(w[1].index_count < w[0].index_count && w[1].index_count > 0);
        }
    }
}

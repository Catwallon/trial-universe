//! Voxel structures: buildings made of their own voxels, independent of the planet's
//! lattice. A structure is a dense box of voxels in its own frame (x, y horizontal,
//! z up), each voxel holding a material index (0 = empty). It is placed on the planet
//! by an anchor (ground point) and a rotation about the local vertical; the planet's
//! voxels and corners are not touched.
//!
//! Rendering: the model is meshed once per level of detail (greedy quads of one
//! material, per-vertex ambient occlusion baked from the voxels) and drawn instanced
//! (`city.rs` places the instances, `shaders/structure.*` shade them). Materials are a
//! fixed palette mirrored in `shaders/structure.frag`.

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
pub const MATERIALS: usize = 14;

/// Levels of detail: level k has voxels 2^k times larger.
pub const LODS: usize = 8;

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

    /// Fill from a material function of the voxel centre (model frame, m), on all cores.
    pub fn from_fn(dims: [usize; 3], voxel: f64, origin: [f64; 3], f: impl Fn(f64, f64, f64) -> u8 + Sync) -> Model {
        let mut data = vec![EMPTY; dims[0] * dims[1] * dims[2]];
        let layer = dims[0] * dims[1];
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let per = dims[2].div_ceil(threads);
        std::thread::scope(|s| {
            for (c, chunk) in data.chunks_mut(layer * per).enumerate() {
                let f = &f;
                s.spawn(move || {
                    for (i, v) in chunk.iter_mut().enumerate() {
                        let z = c * per + i / layer;
                        let y = (i % layer) / dims[0];
                        let x = i % dims[0];
                        let p = |k: usize, a: usize| origin[a] + (k as f64 + 0.5) * voxel;
                        *v = f(p(x, 0), p(y, 1), p(z, 2));
                    }
                });
            }
        });
        Model { dims, voxel, origin, data }
    }

    /// Half resolution: a 2×2×2 block is solid when at least 3 of its voxels are; its
    /// material is drawn at random (hashed block position) among the block's visible
    /// voxels (those with an empty neighbour), so a facade keeps its average look from
    /// afar: as many lit windows, as much glass and metal.
    pub fn downsample(&self) -> Model {
        let dims = [self.dims[0].div_ceil(2), self.dims[1].div_ceil(2), self.dims[2].div_ceil(2)];
        let mut data = vec![EMPTY; dims[0] * dims[1] * dims[2]];
        for z in 0..dims[2] {
            for y in 0..dims[1] {
                for x in 0..dims[0] {
                    let mut solid = 0;
                    let mut votes = [0u32; MATERIALS];
                    let mut any = [0u32; MATERIALS];
                    let mut n_votes = 0;
                    for c in 0..8 {
                        let (px, py, pz) = ((2 * x + (c & 1)) as i64, (2 * y + ((c >> 1) & 1)) as i64, (2 * z + (c >> 2)) as i64);
                        let m = self.get(px, py, pz);
                        if m == EMPTY {
                            continue;
                        }
                        solid += 1;
                        any[m as usize] += 1;
                        let exposed = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
                            .iter()
                            .any(|&(dx, dy, dz)| !self.solid(px + dx, py + dy, pz + dz));
                        if exposed {
                            votes[m as usize] += 1;
                            n_votes += 1;
                        }
                    }
                    if solid >= 3 {
                        let (v, n) = if n_votes > 0 { (&votes, n_votes) } else { (&any, solid) };
                        let mut pick = (rnd(x as i32, y as i32, z as i32 + 7919 * self.dims[2] as i32) * n as f64) as u32;
                        let mut m = 1;
                        while pick >= v[m] {
                            pick -= v[m];
                            m += 1;
                        }
                        data[x + dims[0] * (y + dims[1] * z)] = m as u8;
                    }
                }
            }
        }
        Model { dims, voxel: self.voxel * 2.0, origin: self.origin, data }
    }
}

/// 12 bytes: corner position in units of the finest level's voxels (model box
/// coordinates), and normal (0..6: ±x, ±y, ±z), material, ambient occlusion (0..3).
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

/// Greedy mesh of a model: per face direction and slice, the visible faces of one
/// material and identical corner occlusion are merged into rectangles. `scale`:
/// finest-level voxels per voxel of this model.
pub fn mesh(m: &Model, scale: u16, verts: &mut Vec<SVertex>, idx: &mut Vec<u32>) -> MeshRange {
    let first_index = idx.len() as u32;
    let vertex_offset = verts.len() as i32;
    let base = verts.len();
    let d = [m.dims[0] as i64, m.dims[1] as i64, m.dims[2] as i64];
    for (dir, &(n, s, a, b)) in DIRS.iter().enumerate() {
        let (na, nb) = (d[a] as usize, d[b] as usize);
        // Face key: material + 4 corner occlusions (0 = none).
        let mut mask = vec![0u32; na * nb];
        for k in 0..d[n] {
            mask.iter_mut().for_each(|v| *v = 0);
            let mut any = false;
            for jb in 0..d[b] {
                for ja in 0..d[a] {
                    let mut c = [0i64; 3];
                    c[n] = k;
                    c[a] = ja;
                    c[b] = jb;
                    let mat = m.get(c[0], c[1], c[2]);
                    if mat == EMPTY {
                        continue;
                    }
                    let mut o = c;
                    o[n] += s;
                    if m.solid(o[0], o[1], o[2]) {
                        continue;
                    }
                    // Corner occlusion, in the plane just outside the face.
                    let at = |da: i64, db: i64| {
                        let mut q = o;
                        q[a] += da;
                        q[b] += db;
                        m.solid(q[0], q[1], q[2]) as u32
                    };
                    let mut key = mat as u32;
                    for (ci, (sa, sb)) in [(-1, -1), (1, -1), (1, 1), (-1, 1)].into_iter().enumerate() {
                        let (s1, s2, cc) = (at(sa, 0), at(0, sb), at(sa, sb));
                        let occ = if s1 == 1 && s2 == 1 { 3 } else { s1 + s2 + cc };
                        key |= occ << (8 + 2 * ci);
                    }
                    mask[ja as usize + na * jb as usize] = key | 1 << 31;
                    any = true;
                }
            }
            if !any {
                continue;
            }
            // Greedy rectangles.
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
                    // Emit the quad.
                    let plane = if s > 0 { k + 1 } else { k };
                    let occ = |ci: u32| (3 - ((key >> (8 + 2 * ci)) & 3)) as u8;
                    let vi = (verts.len() - base) as u32;
                    for (ci, (ca, cb)) in [(0, 0), (w, 0), (w, h), (0, h)].into_iter().enumerate() {
                        let mut p = [0u16; 4];
                        p[n] = plane as u16 * scale;
                        p[a] = (ja + ca) as u16 * scale;
                        p[b] = (jb + cb) as u16 * scale;
                        verts.push(SVertex { pos: p, attr: [dir as u8, (key & 0xff) as u8, occ(ci as u32), 0] });
                    }
                    let ao = |ci: u32| occ(ci) as u32;
                    // Split along the brighter diagonal (no occlusion anisotropy).
                    if ao(0) + ao(2) >= ao(1) + ao(3) {
                        idx.extend_from_slice(&[vi, vi + 1, vi + 2, vi, vi + 2, vi + 3]);
                    } else {
                        idx.extend_from_slice(&[vi + 1, vi + 2, vi + 3, vi + 1, vi + 3, vi]);
                    }
                    ja += w;
                }
            }
        }
    }
    MeshRange { first_index, index_count: idx.len() as u32 - first_index, vertex_offset }
}

/// All levels of a model meshed into shared buffers.
pub struct Meshes {
    pub verts: Vec<SVertex>,
    pub idx: Vec<u32>,
    pub lods: [MeshRange; LODS],
    pub voxel: f64,
    pub origin: [f64; 3],
    /// Bounding sphere around the anchor: centre height (m) and radius (m).
    pub bound_z: f64,
    pub bound_r: f64,
}

pub fn build_meshes(m: &Model) -> Meshes {
    let mut verts = Vec::new();
    let mut idx = Vec::new();
    let mut lods = [MeshRange::default(); LODS];
    let mut level = None::<Model>;
    for (l, range) in lods.iter_mut().enumerate() {
        let cur = level.as_ref().unwrap_or(m);
        *range = mesh(cur, 1 << l, &mut verts, &mut idx);
        let next = cur.downsample();
        level = Some(next);
    }
    // Coarse levels round the box up to whole coarse voxels.
    let coarse = 1usize << (LODS - 1);
    let ext = |a: usize| (m.origin[a], m.origin[a] + (m.dims[a].div_ceil(coarse) * coarse) as f64 * m.voxel);
    let (x, y, z) = (ext(0), ext(1), ext(2));
    let half = [(x.1 - x.0) * 0.5, (y.1 - y.0) * 0.5, (z.1 - z.0) * 0.5];
    Meshes {
        verts,
        idx,
        lods,
        voxel: m.voxel,
        origin: m.origin,
        bound_z: (z.0 + z.1) * 0.5,
        bound_r: (half[0] * half[0] + half[1] * half[1] + half[2] * half[2]).sqrt(),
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

/// Regular-octagon "radius" (apothem) of a point.
fn oct(x: f64, y: f64) -> f64 {
    x.abs().max(y.abs()).max((x.abs() + y.abs()) * S2)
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

/// Floors (m) of the main core: storeys start above the podium deck.
const DECK: f64 = 14.0;
const STOREY: f64 = 3.5;
const PYLON: f64 = 21.0;

/// Half-width of the core: three setbacks.
fn core_w(z: f64) -> f64 {
    if z < 95.0 {
        16.0
    } else if z < 175.0 {
        13.5
    } else if z < 250.0 {
        11.0
    } else {
        8.0
    }
}

/// Needle spire with collars and a beacon.
fn spire(x: f64, y: f64, z: f64) -> Option<u8> {
    if z < 318.0 {
        return None;
    }
    let rc = x.hypot(y);
    if z < 346.0 {
        for (i, disc) in [324.0, 332.0, 340.0].into_iter().enumerate() {
            if (z - disc).abs() < 0.5 && rc < 2.4 - i as f64 * 0.5 {
                return Some(GOLD);
            }
        }
        let r = 1.5 - (z - 318.0) / 28.0 * 1.0;
        return Some(if rc < r {
            if (z - 318.0).rem_euclid(4.0) < 0.5 { STRIP_CYAN } else { DARK_METAL }
        } else {
            EMPTY
        });
    }
    Some(if z < 349.0 && rc < 0.75 { BEACON } else { EMPTY })
}

/// Crown: a halo ring, four flared blades, a gold cap and a glowing lantern.
fn crown(x: f64, y: f64, z: f64) -> Option<u8> {
    if !(270.0..318.0).contains(&z) {
        return None;
    }
    let rc = x.hypot(y);
    let (ax, ay) = (x.abs(), y.abs());
    let (t, m) = (ax.min(ay), ax.max(ay));
    // Halo: torus with lamps, held by four diagonal spokes.
    let d = ((rc - 13.0).powi(2) + (z - 292.0).powi(2)).sqrt();
    if d < 0.9 {
        let seg = (y.atan2(x) / TAU * 48.0).rem_euclid(1.0);
        return Some(if seg < 0.25 { LAMP } else { GOLD });
    }
    if (z - 292.0).abs() < 0.5 && (ax - ay).abs() * S2 < 0.5 && rc < 13.0 {
        return Some(DARK_METAL);
    }
    // Blades along the axes: widen up to the halo, then sweep in to the spire.
    if t < 0.75 {
        let reach = if z < 300.0 { 8.0 + (z - 270.0) / 30.0 * 6.0 } else { 14.0 - (z - 300.0) / 18.0 * 13.0 };
        if m < reach {
            return Some(if m > reach - 0.6 { STRIP_CYAN } else { DARK_METAL });
        }
    }
    let o = oct(x, y);
    if (304.0..306.0).contains(&z) {
        return (o < 8.5).then_some(GOLD);
    }
    if z >= 306.0 {
        let w = 7.0 - (z - 306.0) * 0.5;
        if o < w {
            // Lantern: glowing glass between dark ribs.
            let rib = (y.atan2(x) / TAU * 16.0).rem_euclid(1.0) < 0.2 || (z - 306.0).rem_euclid(3.0) < 0.5;
            return Some(if o > w - 0.6 && !rib { WINDOW_COOL } else { DARK_METAL });
        }
        return Some(EMPTY);
    }
    None
}

/// Four slender pylons on the diagonals, with collars, slit windows, an outward light
/// strip, a tapered cap, a mast and a beacon.
fn pylons(x: f64, y: f64, z: f64) -> Option<u8> {
    if !(DECK..264.0).contains(&z) {
        return None;
    }
    let (sx, sy) = (if x < 0.0 { -1.0 } else { 1.0 }, if y < 0.0 { -1.0 } else { 1.0 });
    let (lx, ly) = (x - sx * PYLON, y - sy * PYLON);
    let id = (sx > 0.0) as i32 + 2 * (sy > 0.0) as i32;
    let out = (lx * sx + ly * sy) * S2;
    let lat = (lx * sy - ly * sx) * S2;
    let r = oct(lx, ly);
    let rl = lx.hypot(ly);
    if z < 230.0 {
        let rad = 4.5 - (z - DECK) / (230.0 - DECK);
        let zc = (z - DECK).rem_euclid(24.0);
        if zc < 1.0 && r < rad + 0.8 {
            return Some(GOLD);
        }
        if zc < 1.5 && r < rad + 0.8 && r > rad + 0.3 && (rl * lat.atan2(out)).rem_euclid(2.0) < 0.5 {
            return Some(LAMP);
        }
        if r >= rad {
            return None;
        }
        if out > rad - 0.75 && lat.abs() < 0.5 {
            return Some(STRIP_CYAN);
        }
        let fz = (z - DECK).rem_euclid(STOREY);
        if fz > 1.0 && r > rad - 1.0 {
            let a = ly.atan2(lx) / TAU * 24.0;
            if a.rem_euclid(1.0) > 0.3 {
                // Recessed slit window.
                if r > rad - 0.5 {
                    return Some(EMPTY);
                }
                return Some(window(id, ((z - DECK) / STOREY) as i32, a.floor() as i32));
            }
        }
        return Some(PANEL);
    }
    if z < 248.0 {
        let rr = 3.5 * (1.0 - (z - 230.0) / 18.0) + 0.3;
        return (r < rr).then(|| if (z - 230.0).rem_euclid(3.0) < 0.5 { GOLD } else { DARK_METAL });
    }
    if z < 262.0 {
        return (rl < 0.5).then_some(GRILLE);
    }
    (rl < 0.7).then_some(BEACON)
}

/// Sky bridges from the core to each pylon, at three heights.
fn bridges(x: f64, y: f64, z: f64) -> Option<u8> {
    for zb in [60.0, 132.0, 206.0] {
        if !(zb..zb + 3.5).contains(&z) {
            continue;
        }
        let lat = (x.abs() - y.abs()).abs() * S2;
        let along = (x.abs() + y.abs()) * S2;
        if lat < 1.75 && along > 8.0 && along < PYLON * 2f64.sqrt() {
            let fz = z - zb;
            if fz < 0.5 {
                return Some(if lat < 0.25 { STRIP_CYAN } else { DARK_METAL });
            }
            if fz >= 3.0 {
                return Some(GOLD);
            }
            if lat > 1.25 {
                return Some(if along.rem_euclid(2.0) < 0.5 { DARK_METAL } else { WINDOW_COOL });
            }
            return Some(CONCRETE);
        }
    }
    None
}

/// Two landing rings cantilevered around the core, with pad markings, rim lamps and
/// eight braces underneath.
fn rings(x: f64, y: f64, z: f64) -> Option<u8> {
    let rc = x.hypot(y);
    for (zr, w) in [(112.0, 13.5), (190.0, 11.0)] {
        if rc < w || rc > 30.0 {
            continue;
        }
        let a = y.atan2(x);
        if (zr..zr + 1.0).contains(&z) {
            if rc > 29.5 {
                return Some(if (a / TAU * 90.0).rem_euclid(1.0) < 0.3 { LAMP } else { GOLD });
            }
            if (rc - 25.0).abs() < 0.5 || ((rc - 20.0).abs() < 0.5 && (a / TAU * 24.0).rem_euclid(1.0) < 0.5) {
                return Some(PAD);
            }
            return Some(DARK_METAL);
        }
        // Railing posts on the rim.
        if (zr + 1.0..zr + 2.0).contains(&z) && rc > 29.5 && (a / TAU * 90.0).rem_euclid(1.0) < 0.3 {
            return Some(DARK_METAL);
        }
        if z < zr && z > zr - 10.0 && rc < 29.5 {
            let k = ((a - PI / 8.0) / (PI / 4.0)).round();
            let lat = rc * (a - (PI / 8.0 + k * PI / 4.0)).sin().abs();
            let zbot = zr - 10.0 * (1.0 - (rc - w) / (29.5 - w));
            if lat < 0.5 && z > zbot && z < zbot + 1.5 {
                return Some(DARK_METAL);
            }
        }
    }
    None
}

/// Main core: a notched square shaft with three setbacks and terraces, storeys of
/// recessed windows between flush mullions, spandrel panels with rooftop units on
/// them, and a light-edged fin down the middle of each facade.
fn core(x: f64, y: f64, z: f64) -> Option<u8> {
    if !(DECK..304.0).contains(&z) {
        return None;
    }
    let w = core_w(z);
    let (ax, ay) = (x.abs(), y.abs());
    let (t, m) = (ax.min(ay), ax.max(ay));
    let side = if ax > ay { (x > 0.0) as i32 } else { 2 + (y > 0.0) as i32 };
    // Terraces at the setbacks, with a lamp-lit railing.
    for (zs, wp) in [(95.0, 16.0), (175.0, 13.5), (250.0, 11.0)] {
        let terrace = m < wp + 0.5 && ax + ay < wp * 1.55 + 0.7;
        if (zs..zs + 1.0).contains(&z) && terrace {
            return Some(if m > wp - 0.5 { GOLD } else { DARK_METAL });
        }
        if (zs + 1.0..zs + 2.0).contains(&z) && terrace && m > wp && m >= w {
            return Some(if t.rem_euclid(3.0) < 0.5 { LAMP } else { GLASS });
        }
    }
    // Facade fins.
    if z < 250.0 && t < 0.5 && m >= w && m < w + 2.5 {
        return Some(if m >= w + 2.0 { STRIP_CYAN } else { DARK_METAL });
    }
    let notch = z < 250.0 && ax > w - 2.5 && ay > w - 2.5;
    let chamfer = ax + ay - w * 1.55;
    let fz = (z - DECK).rem_euclid(STOREY);
    let floor = ((z - DECK) / STOREY) as i32;
    if m >= w || chamfer >= 0.0 || notch {
        // Rooftop units hung on the spandrels.
        if m < w + 0.5 && fz < 1.0 && chamfer < 0.0 && !notch && t > 1.5 && t < w - 3.0 {
            let col = (t / 1.5) as i32;
            if rnd(side + 7, floor, col) < 0.1 {
                return Some(GRILLE);
            }
        }
        return None;
    }
    // Notch walls: dark, with a light line in the inner corner.
    if z < 250.0 && ax > w - 3.0 && ay > w - 3.0 {
        return Some(if ax < w - 2.5 + 0.5 && ay < w - 2.5 + 0.5 { STRIP_CYAN } else { DARK_METAL });
    }
    let flat = w - m;
    let diag = -chamfer * S2;
    let depth = flat.min(diag);
    if depth >= 1.0 {
        return Some(CONCRETE);
    }
    if fz < 1.0 {
        return Some(PANEL);
    }
    let col_coord = if diag < flat { (ax - ay) * S2 } else { t };
    if col_coord.rem_euclid(1.5) < 0.5 {
        return Some(DARK_METAL);
    }
    if depth < 0.5 {
        return Some(EMPTY);
    }
    Some(window(side, floor, (col_coord / 1.5).floor() as i32))
}

/// Podium: a stepped octagon on a deep foundation (it reaches down into sloping
/// ground), shopfronts between columns, four lit entrances, buttress fins, a ribbed
/// upper storey with light slots, and a deck cluttered with rooftop units.
fn podium(x: f64, y: f64, z: f64) -> Option<u8> {
    if z >= DECK + 1.0 {
        return None;
    }
    let o = oct(x, y);
    let (ax, ay) = (x.abs(), y.abs());
    let (t, m) = (ax.min(ay), ax.max(ay));
    let perim = y.atan2(x) * o;
    if z < 13.0 && (5.0..6.0).contains(&t) && m > 30.0 && m < 38.0 - z.max(0.0) * (5.0 / 13.0) {
        return Some(if z > 0.0 && m > 37.5 - z.max(0.0) * (5.0 / 13.0) && (z % 2.0) < 0.5 { LAMP } else { CONCRETE });
    }
    if z < 0.0 {
        return (o < 34.0).then_some(STONE);
    }
    if z < 1.0 {
        return (o < 35.0).then_some(STONE);
    }
    if z < 6.0 {
        if t < 4.0 && m > 27.0 && z < 5.0 {
            return Some(if o < 33.5 { EMPTY } else { return None });
        }
        if t < 4.0 && m > 26.5 && z < 5.0 {
            return Some(if t.rem_euclid(2.0) < 0.5 { DARK_METAL } else { WINDOW_COOL });
        }
        if t < 4.5 && z >= 5.0 && m > 27.0 && o < 33.6 {
            return Some(LAMP);
        }
        if o >= 33.5 {
            return None;
        }
        if o > 33.0 && perim.rem_euclid(3.0) > 0.75 && (1.5..4.5).contains(&z) {
            return Some(if perim.rem_euclid(3.0) < 1.25 { DARK_METAL } else { WINDOW_LIT });
        }
        return Some(CONCRETE);
    }
    if z < 7.0 {
        return (o < 34.5).then_some(GOLD);
    }
    if z < 13.0 {
        let rr = if (z - 7.0).rem_euclid(1.0) < 0.5 { 32.0 } else { 31.5 };
        if o >= rr {
            return None;
        }
        return Some(if o > rr - 0.5 && perim.rem_euclid(6.0) < 0.5 { STRIP_CYAN } else { PANEL });
    }
    if z < DECK {
        return (o < 33.0).then(|| if o > 32.5 { GOLD } else { DARK_METAL });
    }
    // Deck clutter: rooftop units on a 2 m grid, away from the core and the pylons.
    let (cx, cy) = ((x / 2.0).floor() as i32, (y / 2.0).floor() as i32);
    let pylon = (ax - PYLON).hypot(ay - PYLON) < 6.5;
    if o < 30.0 && m > 18.0 && !pylon && rnd(cx, cy, 99) < 0.15 {
        return Some(GRILLE);
    }
    None
}

fn tower_at(x: f64, y: f64, z: f64) -> u8 {
    spire(x, y, z)
        .or_else(|| crown(x, y, z))
        .or_else(|| pylons(x, y, z))
        .or_else(|| bridges(x, y, z))
        .or_else(|| rings(x, y, z))
        .or_else(|| core(x, y, z))
        .or_else(|| podium(x, y, z))
        .unwrap_or(EMPTY)
}

/// The first structure: a 350 m sci-fi tower of 50 cm voxels (80 × 80 × 380 m box,
/// 30 m of it foundation below the anchor).
pub fn sci_fi_tower() -> Model {
    Model::from_fn([160, 160, 760], 0.5, [-40.0, -40.0, -30.0], tower_at)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tower_has_all_parts() {
        let m = sci_fi_tower();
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

    #[test]
    fn meshes_close_and_shrink_with_lod() {
        let m = sci_fi_tower();
        let meshes = build_meshes(&m);
        for (l, r) in meshes.lods.iter().enumerate() {
            println!("lod {l}: {} triangles", r.index_count / 3);
        }
        for w in meshes.lods.windows(2) {
            assert!(w[1].index_count < w[0].index_count && w[1].index_count > 0);
        }
        // Every corner inside the bounding sphere.
        for v in &meshes.verts {
            let p: Vec<f64> = (0..3).map(|a| v.pos[a] as f64 * m.voxel + m.origin[a]).collect();
            let r = (p[0] * p[0] + p[1] * p[1] + (p[2] - meshes.bound_z).powi(2)).sqrt();
            assert!(r <= meshes.bound_r + 1e-9, "{p:?}");
        }
    }

    #[test]
    fn greedy_cube_is_six_quads() {
        let m = Model::from_fn([4, 4, 4], 1.0, [0.0; 3], |_, _, _| CONCRETE);
        let (mut v, mut i) = (vec![], vec![]);
        let r = mesh(&m, 1, &mut v, &mut i);
        assert_eq!(r.index_count, 36);
    }
}

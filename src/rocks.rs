//! Rocks: one scanned rock (tools/convert_rocks.py builds its 4 LODs), turned into
//! pebbles, stones and boulders by random 3D rotation, non-uniform stretch, size and
//! burial; placed procedurally per 32 m cell like the trees.
//!
//! - Rocky ground (steep landform) gets boulder fields and scree; meadows a few stones
//!   and the odd erratic boulder; beaches pebbles. Nothing under the polar snow or the
//!   sea. Boulders gather in clusters (fields::rock_clusters).
//! - LOD and draw distance come from the rock's size on screen, so a 6 m boulder stays
//!   visible far away while pebbles disappear quickly.
//! - Shadows like the trees: rocks of 40 cm and more are also drawn into the sun's
//!   shadow cascades, including off-screen ones whose shadow reaches the view; within a
//!   bucket, instances are ordered by the first cascade they can reach, so cascade i
//!   draws a prefix.

use crate::lod::View;
use crate::mesh::{TileKey, oct_encode};
use crate::planet::{self, N, RADIUS, VOXEL};
use crate::terrain::terrain;
use crate::trees::visible_cells;
use crate::fields;
use crate::shadow::CASCADES;
use crossbeam_channel::{Receiver, Sender};
use glam::{DQuat, DVec3, Vec3};
use rustc_hash::FxHashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const LODS: usize = 4;
pub const MAX_INSTANCES: usize = 1 << 19; // on-screen instances + their copies per shadow cascade
const MAX_DIST: f64 = 1500.0;
/// Source rock size (m): sizes below are in these units.
const BASE: f64 = 0.7;
/// Longest rock shadow considered (m): a 6.5 m boulder under an 8° sun.
const SHADOW_SWEEP: f64 = 50.0;
/// Smaller rocks cast no shadow (invisible next to the cost).
const MIN_SHADOW_SIZE: f64 = 0.4;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct RockVertex {
    pub pos: [f32; 3],
    pub normal: u32,
    pub uv: [f32; 2],
}

/// 48 bytes: position (camera-relative) + scale, orientation, non-uniform stretch.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct RockInstance {
    pub pos_scale: [f32; 4],
    pub quat: [f32; 4],
    pub stretch: [f32; 4],
}

pub struct RockAssets {
    pub vertices: Vec<RockVertex>,
    pub indices: Vec<u32>,
    /// (first index, index count, vertex offset) per LOD.
    pub lods: [(u32, u32, i32); LODS],
    pub tex_size: u32,
    /// albedo (sRGB), normal, (AO=1, roughness, 0)
    pub textures: [Vec<u8>; 3],
}

pub fn default_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/rocks")
}

pub fn load(dir: &Path) -> Option<RockAssets> {
    let b = std::fs::read(dir.join("rocks.bin")).ok()?;
    if &b[0..4] != b"ROCK" {
        return None;
    }
    let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let f = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let nlods = u(12) as usize;
    let mut o = 16;
    let (mut vertices, mut indices) = (Vec::new(), Vec::new());
    let mut lods = [(0, 0, 0); LODS];
    for l in 0..nlods.min(LODS) {
        let (nv, ni) = (u(o) as usize, u(o + 4) as usize);
        o += 8;
        let base = vertices.len() as i32;
        for _ in 0..nv {
            let n = Vec3::new(f(o + 12), f(o + 16), f(o + 20)).normalize_or(Vec3::Y);
            vertices.push(RockVertex { pos: [f(o), f(o + 4), f(o + 8)], normal: oct_encode(n), uv: [f(o + 24), f(o + 28)] });
            o += 32;
        }
        let first = indices.len() as u32;
        for _ in 0..ni {
            indices.push(u(o));
            o += 4;
        }
        lods[l] = (first, ni as u32, base);
    }
    let size = 2048u32;
    let t = dir.join("textures");
    let open = |name: &str| -> Option<image::DynamicImage> {
        let path = ["jpeg", "jpg", "png"].iter().map(|e| t.join(format!("{name}.{e}"))).find(|p| p.exists())?;
        let img = image::open(path).ok()?;
        Some(img.resize_exact(size, size, image::imageops::FilterType::Triangle))
    };
    let (albedo, normal, rough) = std::thread::scope(|s| {
        let a = s.spawn(|| open("rock_basecolor").map(|i| i.to_rgba8().into_raw()));
        let n = s.spawn(|| open("rock_normal").map(|i| i.to_rgba8().into_raw()));
        let r = s.spawn(|| open("rock_roughness").map(|i| i.to_luma8()));
        (a.join().ok().flatten(), n.join().ok().flatten(), r.join().ok().flatten())
    });
    let ors = rough?.pixels().flat_map(|r| [255, r[0], 0, 255]).collect();
    Some(RockAssets { vertices, indices, lods, tex_size: size, textures: [albedo?, normal?, ors] })
}

// ------------------------------------------------------------------ placement

#[derive(Clone, Copy)]
struct Instance {
    pos: DVec3,
    scale: f32,
    quat: [f32; 4],
    stretch: [f32; 3],
}

#[inline]
fn mix64(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 33;
    h = h.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    h ^ (h >> 33)
}

fn smoothstep(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Deterministic rocks of one 32 m cell.
fn gen_cell(key: TileKey, sea: f64) -> Vec<Instance> {
    let t = terrain();
    let face = key.face as usize;
    let (x0, _, y0, _) = key.extent();
    let mut out = Vec::new();
    let seed = mix64(((key.face as u64) << 56) ^ ((key.x as u64) << 28) ^ key.y as u64 ^ 0x5_0C4);
    // Two passes: large rocks on an 8 m grid, small ones on a 4 m grid.
    for (pass, step, n) in [(0u64, 32i64, 4i64), (1, 16, 8)] {
        for gy in 0..n {
            for gx in 0..n {
                let mut h = mix64(seed ^ (pass << 40) ^ (gy * n + gx) as u64);
                let mut rnd = || {
                    h = mix64(h.wrapping_add(0x9E37_79B9_7F4A_7C15));
                    (h >> 11) as f64 / (1u64 << 53) as f64
                };
                let (fi, fj) = ((x0 + gx * step) as f64 + rnd() * step as f64, (y0 + gy * step) as f64 + rnd() * step as f64);
                if fi >= N as f64 || fj >= N as f64 {
                    continue;
                }
                let dir = planet::face_dir(face, fi, fj);
                let ground = t.height(dir, 2.0 * VOXEL);
                let alt = ground - sea;
                // No rocks under the polar snow or in the sea.
                if alt < -0.3 || dir.y.abs() + alt * 2e-5 > 0.83 {
                    continue;
                }
                let lo = t.height(dir, 64.0);
                let ge = (t.height(planet::face_dir(face, fi + 64.0, fj), 64.0) - lo) / 16.0;
                let gn = (t.height(planet::face_dir(face, fi, fj + 64.0), 64.0) - lo) / 16.0;
                let grad = (ge * ge + gn * gn).sqrt();
                let rocky = smoothstep(9.0, 17.0, grad.atan().to_degrees());
                let cluster = 0.3 + 1.4 * smoothstep(0.45, 0.75, fields::rock_clusters(dir) as f64);
                let beach = if alt < 4.0 { 1.0 } else { 0.0 };
                let (p, size) = if pass == 0 {
                    // Boulders: fields on rocky ground, erratics elsewhere.
                    let p = (0.04 + 0.7 * rocky) * cluster;
                    let r = rnd();
                    let size = if r < 0.06 * (0.3 + rocky) {
                        3.5 + 3.0 * rnd() // big
                    } else if r < 0.7 {
                        1.2 + 2.3 * rnd() // boulder
                    } else {
                        0.5 + 0.7 * rnd() // stone
                    };
                    (p, size)
                } else {
                    // Scree, stones and pebbles.
                    let p = (0.06 + 0.6 * rocky + 0.25 * beach) * cluster;
                    let size = if rnd() < 0.6 { 0.15 + 0.25 * rnd() } else { 0.4 + 0.6 * rnd() };
                    (p, size)
                };
                if rnd() >= p {
                    continue;
                }
                // Uniform random 3D orientation, then onto the local vertical.
                let q_rand = {
                    let (u1, u2, u3) = (rnd(), rnd() * std::f64::consts::TAU, rnd() * std::f64::consts::TAU);
                    let (a, b) = ((1.0 - u1).sqrt(), u1.sqrt());
                    DQuat::from_xyzw(a * u2.sin(), a * u2.cos(), b * u3.sin(), b * u3.cos())
                };
                let q = DQuat::from_rotation_arc(DVec3::Y, dir) * q_rand;
                let stretch = [0.8 + 0.45 * rnd() as f32, 0.7 + 0.4 * rnd() as f32, 0.8 + 0.45 * rnd() as f32];
                // The mesh is centred: its centre sits a little above the ground so a
                // part of the rock stays buried (more on slopes, so the uphill side
                // doesn't float).
                let lift = size * (0.12 - 0.25 * grad.min(0.8));
                out.push(Instance {
                    pos: dir * (RADIUS + ground + lift),
                    scale: (size / BASE) as f32,
                    quat: [q.x as f32, q.y as f32, q.z as f32, q.w as f32],
                    stretch,
                });
            }
        }
    }
    out
}

struct Cell {
    rocks: Option<Arc<Vec<Instance>>>,
    pending: bool,
    last_used: u64,
}

/// One instanced draw of the rock at `lod`.
#[derive(Clone, Copy)]
pub struct Bucket {
    pub lod: u8,
    pub first: u32,
    pub count: u32,
    /// On screen (else only drawn into the shadow maps).
    pub screen: bool,
    /// Number of leading instances drawn into each shadow cascade.
    pub cascade: [u32; CASCADES],
}

#[derive(Default, Clone, Copy)]
pub struct Stats {
    pub rocks: usize,
    pub missing: usize,
}

pub struct Rocks {
    cells: FxHashMap<TileKey, Cell>,
    job_tx: Option<Sender<(TileKey, f64)>>,
    done_rx: Receiver<(TileKey, f64, Vec<Instance>)>,
    workers: Vec<std::thread::JoinHandle<()>>,
    in_flight: usize,
    sea: f64,
    frame: u64,
    /// Per (LOD, shadow only): (cascades reached: bit mask, instance).
    lists: Vec<Vec<(u8, RockInstance)>>,
    /// Cells received so far (shadow maps drawn before a change miss its rocks).
    pub generation: u64,
    pub stats: Stats,
}

impl Rocks {
    pub fn new() -> Self {
        let (job_tx, job_rx) = crossbeam_channel::unbounded::<(TileKey, f64)>();
        let (done_tx, done_rx) = crossbeam_channel::unbounded();
        let workers = (0..2)
            .map(|w| {
                let (rx, tx) = (job_rx.clone(), done_tx.clone());
                std::thread::Builder::new()
                    .name(format!("rocks-{w}"))
                    .spawn(move || {
                        while let Ok((key, sea)) = rx.recv() {
                            if tx.send((key, sea, gen_cell(key, sea))).is_err() {
                                break;
                            }
                        }
                    })
                    .unwrap()
            })
            .collect();
        Rocks {
            cells: FxHashMap::default(),
            job_tx: Some(job_tx),
            done_rx,
            workers,
            in_flight: 0,
            sea: f64::NAN,
            frame: 0,
            lists: vec![Vec::new(); LODS * 2],
            generation: 0,
            stats: Stats::default(),
        }
    }

    /// Fill `out` with this frame's instances grouped in `buckets`. `reach[i]`: rocks
    /// farther than this from the camera cannot shadow cascade i.
    pub fn update(
        &mut self,
        v: &View,
        tiles: &[(TileKey, (DVec3, f64), bool)],
        sea: f64,
        reach: &[f64; CASCADES],
        casts: impl Fn(DVec3, f64) -> u8,
        out: &mut Vec<RockInstance>,
        buckets: &mut Vec<Bucket>,
    ) {
        self.frame += 1;
        if sea != self.sea {
            self.sea = sea;
            self.cells.clear();
        }
        while let Ok((key, s, rocks)) = self.done_rx.try_recv() {
            self.in_flight -= 1;
            self.generation += 1;
            if let Some(c) = self.cells.get_mut(&key) {
                c.pending = false;
                if s == self.sea {
                    c.rocks = Some(Arc::new(rocks));
                }
            }
        }
        let mut cells = visible_cells(v, tiles, MAX_DIST, 8.0, SHADOW_SWEEP);
        cells.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
        for l in &mut self.lists {
            l.clear();
        }
        // Size on screen (px) of a 1 m object at 1 m.
        let focal = v.viewport_h * 0.5 / v.tan_half_fov_y;
        let (frame, mut count, mut missing) = (self.frame, 0, 0);
        for &(key, _, screen) in &cells {
            let c = self.cells.entry(key).or_insert(Cell { rocks: None, pending: false, last_used: 0 });
            c.last_used = frame;
            let Some(rocks) = &c.rocks else {
                missing += 1;
                if !c.pending && self.in_flight < 128 {
                    c.pending = true;
                    self.in_flight += 1;
                    self.job_tx.as_ref().unwrap().send((key, self.sea)).unwrap();
                }
                continue;
            };
            for r in rocks.iter() {
                let rel = r.pos - v.pos;
                let d = rel.length();
                let size = r.scale as f64 * BASE;
                let px = size * focal / d.max(0.01);
                let lod = match px {
                    x if x > 900.0 => 0,
                    x if x > 160.0 => 1,
                    x if x > 40.0 => 2,
                    x if x > 3.0 => 3,
                    _ => continue,
                };
                // Cascades it shadows: within reach, bounding sphere in the cascade's box.
                let mut mask = 0u8;
                if size >= MIN_SHADOW_SIZE && d <= reach[CASCADES - 1] {
                    let s = r.stretch.iter().fold(0.0f32, |a, &b| a.max(b)) as f64;
                    mask = casts(rel, size * s * 1.25);
                    for (c, &rc) in reach.iter().enumerate() {
                        if d > rc {
                            mask &= !(1 << c);
                        }
                    }
                }
                if !screen && mask == 0 {
                    continue;
                }
                count += screen as usize;
                let inst = RockInstance {
                    pos_scale: [rel.x as f32, rel.y as f32, rel.z as f32, r.scale],
                    quat: r.quat,
                    stretch: [r.stretch[0], r.stretch[1], r.stretch[2], 0.0],
                };
                self.lists[lod * 2 + !screen as usize].push((mask, inst));
            }
        }
        // On-screen instances once; then, per cascade, the casters that land in it.
        out.clear();
        buckets.clear();
        let nl = self.lists.len() / 2;
        for lod in 0..nl {
            let l = &self.lists[lod * 2];
            let n = l.len().min(MAX_INSTANCES - out.len());
            if n == 0 {
                continue;
            }
            buckets.push(Bucket { lod: lod as u8, first: out.len() as u32, count: n as u32, screen: true, cascade: [0; CASCADES] });
            out.extend(l[..n].iter().map(|e| e.1));
        }
        for c in 0..CASCADES {
            for lod in 0..nl {
                let first = out.len();
                for l in &self.lists[lod * 2..lod * 2 + 2] {
                    let room = MAX_INSTANCES - out.len();
                    out.extend(l.iter().filter(|e| e.0 & (1 << c) != 0).map(|e| e.1).take(room));
                }
                let n = (out.len() - first) as u32;
                if n == 0 {
                    continue;
                }
                let mut cascade = [0; CASCADES];
                cascade[c] = n;
                buckets.push(Bucket { lod: lod as u8, first: first as u32, count: n, screen: false, cascade });
            }
        }
        if frame % 60 == 0 {
            self.cells.retain(|_, c| c.pending || c.last_used + 300 > frame);
        }
        self.stats = Stats { rocks: count, missing };
    }
}

impl Drop for Rocks {
    fn drop(&mut self) {
        self.job_tx = None;
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placement_is_deterministic_and_above_sea() {
        let mut total = 0;
        for i in 0..400u32 {
            let key = TileKey { face: (i % 6) as u8, level: crate::trees::CELL_LEVEL, x: 1500 + i * 11, y: 700 + i * 5 };
            let a = gen_cell(key, 0.0);
            assert_eq!(a.len(), gen_cell(key, 0.0).len());
            for r in &a {
                assert!(r.pos.length() - RADIUS > -10.0);
                assert!(r.scale > 0.1 && r.scale < 12.0);
            }
            total += a.len();
        }
        assert!(total > 0, "no rocks at all");
    }
}

//! Pine trees: assets (converted by tools/convert_trees.py), procedural placement and
//! per-frame instance lists.
//!
//! - Placement is deterministic: the planet is cut into 32 m cells (quadtree level 2);
//!   each cell has 8×8 candidates on a jittered 4 m grid. A candidate becomes a tree
//!   with a probability given by the forest field (fields::forest, patches of a few km)
//!   or, outside forests, a small "scattered tree" probability. Trees grow on grass
//!   only: not on beaches or the sea floor, deserts, rocky slopes or polar caps.
//! - Cells are generated on background threads and cached; the visible set comes from
//!   the terrain tiles the LOD drew this frame (already frustum / horizon culled).
//! - Each tree picks its LOD (3 meshes, then a billboard) from its distance scaled by
//!   its size, and lands in one instance bucket per (species, LOD, on screen or
//!   shadow caster only): one instanced draw per bucket. Off-screen trees are kept
//!   when their shadow can be on screen (a tree behind the camera, sun behind too).
//! - Within a bucket, instances are ordered by the first shadow cascade they can
//!   reach: cascade i draws a prefix of each bucket.

use crate::lod::View;
use crate::mesh::{self, TileKey};
use crate::planet::{self, N, RADIUS, VOXEL};
use crate::terrain::terrain;
use crate::{fields, mesh::oct_encode};
use crossbeam_channel::{Receiver, Sender};
use glam::{DQuat, DVec3, Vec3};
use crate::shadow::{CASCADES, TREE_SWEEP};
use rustc_hash::FxHashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const CELL_LEVEL: u8 = 2; // 32 m
pub const MAX_DIST: f64 = 1500.0;
/// LOD switch distances (m) for a 16 m tree; scaled by each tree's height.
const LOD_DIST: [f64; 3] = [15.0, 35.0, 80.0];
pub const MAX_INSTANCES: usize = 1 << 19; // on-screen instances + their copies per shadow cascade
pub const LODS: usize = 4;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct TreeVertex {
    pub pos: [f32; 3],
    pub normal: u32,
    pub uv: [f32; 2],
    /// x: material (0 bark, 1 needles, 2 + species: billboard), y: baked AO.
    pub mat_ao: [u8; 4],
}

/// Per-instance data (32 bytes): position relative to the camera + scale, orientation.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct TreeInstance {
    pub pos_scale: [f32; 4],
    pub quat: [f32; 4],
}

#[derive(Clone)]
pub struct Species {
    pub name: String,
    pub height: f32,
    /// (first index, index count, vertex offset) per LOD.
    pub lods: [(u32, u32, i32); LODS],
}

pub struct TreeTextures {
    pub detail_size: u32,
    /// Layers: 0 bark, 1 needles. albedo (sRGB, alpha = opacity), normal, (AO, rough, SSS).
    pub detail: [Vec<u8>; 3],
    pub bb_size: u32,
    /// One layer per species, same three maps.
    pub billboard: [Vec<u8>; 3],
}

pub struct TreeAssets {
    pub species: Vec<Species>,
    pub vertices: Vec<TreeVertex>,
    pub indices: Vec<u32>,
    pub textures: TreeTextures,
}

pub fn default_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/trees")
}

fn read_meshes(path: &Path) -> Option<(Vec<Species>, Vec<TreeVertex>, Vec<u32>)> {
    let b = std::fs::read(path).ok()?;
    let mut o = 0usize;
    let mut take = |n: usize| {
        let s = &b[o..o + n];
        o += n;
        s
    };
    if take(4) != b"TREE" {
        return None;
    }
    let u32_ = |s: &[u8]| u32::from_le_bytes(s.try_into().unwrap());
    let _version = u32_(take(4));
    let count = u32_(take(4)) as usize;
    let (mut species, mut vertices, mut indices) = (Vec::new(), Vec::new(), Vec::new());
    for k in 0..count {
        let nl = take(1)[0] as usize;
        let name = String::from_utf8_lossy(take(nl)).into_owned();
        let height = f32::from_le_bytes(take(4).try_into().unwrap());
        let _radius = take(4);
        let mut lods = [(0, 0, 0); LODS];
        for (l, lod) in lods.iter_mut().enumerate() {
            let nv = u32_(take(4)) as usize;
            let ni = u32_(take(4)) as usize;
            let base = vertices.len() as i32;
            for _ in 0..nv {
                let v = take(36);
                let f = |i: usize| f32::from_le_bytes(v[i * 4..i * 4 + 4].try_into().unwrap());
                let n = Vec3::new(f(3), f(4), f(5)).normalize_or_zero();
                let mat = if l == 3 { 2 + k as u8 } else { v[32] };
                vertices.push(TreeVertex {
                    pos: [f(0), f(1), f(2)],
                    normal: oct_encode(if n == Vec3::ZERO { Vec3::Y } else { n }),
                    uv: [f(6), f(7)],
                    mat_ao: [mat, v[33], 0, 0],
                });
            }
            let first = indices.len() as u32;
            for _ in 0..ni {
                indices.push(u32_(take(4)));
            }
            *lod = (first, ni as u32, base);
        }
        species.push(Species { name, height, lods });
    }
    Some((species, vertices, indices))
}

fn load_textures(dir: &Path, species: &[Species]) -> Option<TreeTextures> {
    let t = dir.join("textures");
    let open = |f: &str, size: u32| -> Option<image::DynamicImage> {
        let img = image::open(t.join(f)).ok()?;
        Some(if img.width() == size && img.height() == size {
            img
        } else {
            img.resize_exact(size, size, image::imageops::FilterType::Triangle)
        })
    };
    let (ds, bs) = (2048u32, 512u32);
    // Each job returns three RGBA8 maps for one layer.
    type Layer = [Vec<u8>; 3];
    let bark = move || -> Option<Layer> {
        let ao = open("Bark_ambientocclusion.png", ds)?.to_luma8();
        let r = open("Bark_roughness.png", ds)?.to_luma8();
        let ors = ao.pixels().zip(r.pixels()).flat_map(|(a, r)| [a[0], r[0], 0, 255]).collect();
        Some([open("Bark_basecolor.png", ds)?.to_rgba8().into_raw(), open("Bark_normal.png", ds)?.to_rgba8().into_raw(), ors])
    };
    let needles = move || -> Option<Layer> {
        let mut c = open("Cluster_full_basecolor.png", ds)?.to_rgba8();
        let op = open("Cluster_full_Opacity.png", ds)?.to_luma8();
        for (px, a) in c.pixels_mut().zip(op.pixels()) {
            px[3] = a[0];
        }
        let ao = open("Cluster_full_ambientocclusion.png", ds)?.to_luma8();
        let r = open("Cluster_full_roughness.png", ds)?.to_luma8();
        let ss = open("Cluster_full_SubsurfaceAmount.png", ds)?.to_luma8();
        let ors = ao.pixels().zip(r.pixels()).zip(ss.pixels()).flat_map(|((a, r), s)| [a[0], r[0], s[0], 255]).collect();
        Some([c.into_raw(), open("Cluster_full_normal.png", ds)?.to_rgba8().into_raw(), ors])
    };
    let billboard = move |name: &str| -> Option<Layer> {
        let ss = open(&format!("{name}_Billboard_SS.png"), bs)?.to_luma8();
        let ors = ss.pixels().flat_map(|s| [255, 217, s[0], 255]).collect();
        Some([
            open(&format!("{name}_Billboard_Color.png"), bs)?.to_rgba8().into_raw(),
            open(&format!("{name}_Billboard_Normal.png"), bs)?.to_rgba8().into_raw(),
            ors,
        ])
    };
    let (detail, bb): (Vec<Option<Layer>>, Vec<Option<Layer>>) = std::thread::scope(|s| {
        let d = [s.spawn(bark), s.spawn(needles)];
        let b: Vec<_> = species.iter().map(|sp| s.spawn(move || billboard(&sp.name))).collect();
        (d.into_iter().map(|h| h.join().ok().flatten()).collect(), b.into_iter().map(|h| h.join().ok().flatten()).collect())
    });
    let concat = |layers: Vec<Option<Layer>>| -> Option<[Vec<u8>; 3]> {
        let mut out = [vec![], vec![], vec![]];
        for l in layers {
            let l = l?;
            for m in 0..3 {
                out[m].extend_from_slice(&l[m]);
            }
        }
        Some(out)
    };
    Some(TreeTextures { detail_size: ds, detail: concat(detail)?, bb_size: bs, billboard: concat(bb)? })
}

/// Load the converted tree pack, if present.
pub fn load(dir: &Path) -> Option<TreeAssets> {
    let (species, vertices, indices) = read_meshes(&dir.join("trees.bin"))?;
    let textures = load_textures(dir, &species)?;
    Some(TreeAssets { species, vertices, indices, textures })
}

// ------------------------------------------------------------------ placement

#[derive(Clone, Copy)]
struct Instance {
    pos: DVec3,
    scale: f32,
    quat: [f32; 4],
    species: u8,
}

/// Species indices by size class (from the pack's names).
#[derive(Clone, Default)]
struct Groups {
    large: Vec<u8>,
    big: Vec<u8>,
    medium: Vec<u8>,
    small: Vec<u8>,
    sapling: Vec<u8>,
}

#[inline]
fn mix64(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 33;
    h = h.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    h ^ (h >> 33)
}

/// Deterministic trees of one 32 m cell.
fn gen_cell(key: TileKey, sea: f64, g: &Groups) -> Vec<Instance> {
    let t = terrain();
    let face = key.face as usize;
    let (x0, _, y0, _) = key.extent();
    let mut out = Vec::new();
    const STEP: i64 = 16; // 4 m
    let seed = mix64(((key.face as u64) << 56) ^ ((key.x as u64) << 28) ^ key.y as u64 ^ 0x7EE5);
    for gy in 0..8i64 {
        for gx in 0..8i64 {
            let mut h = mix64(seed ^ (gy * 8 + gx) as u64);
            let mut rnd = || {
                h = mix64(h.wrapping_add(0x9E37_79B9_7F4A_7C15));
                (h >> 11) as f64 / (1u64 << 53) as f64
            };
            let (fi, fj) = ((x0 + gx * STEP) as f64 + rnd() * STEP as f64, (y0 + gy * STEP) as f64 + rnd() * STEP as f64);
            if fi >= N as f64 || fj >= N as f64 {
                continue;
            }
            let dir = planet::face_dir(face, fi, fj);
            let dens = fields::forest(dir) as f64;
            let p = if dens > 0.0 { 0.10 + 0.80 * dens } else { 0.012 };
            if rnd() >= p {
                continue;
            }
            // Grass only (same rules as the terrain materials).
            if fields::aridity(dir) > 0.58 {
                continue;
            }
            let ground = t.height(dir, 2.0 * VOXEL);
            let alt = ground - sea;
            if alt < 4.0 || dir.y.abs() + alt * 2e-5 > 0.78 {
                continue;
            }
            let lo = t.height(dir, 64.0);
            let ge = (t.height(planet::face_dir(face, fi + 64.0, fj), 64.0) - lo) / 16.0;
            let gn = (t.height(planet::face_dir(face, fi, fj + 64.0), 64.0) - lo) / 16.0;
            if (ge * ge + gn * gn).sqrt() > 12f64.to_radians().tan() {
                continue;
            }
            // Big trees in forest cores, young ones on the edges, a mix when scattered.
            let pick = |v: &Vec<u8>, r: f64| v[((r * v.len() as f64) as usize).min(v.len() - 1)];
            let (r1, r2) = (rnd(), rnd());
            let species = if dens > 0.6 {
                match r1 {
                    x if x < 0.30 => pick(&g.large, r2),
                    x if x < 0.70 => pick(&g.big, r2),
                    x if x < 0.92 => pick(&g.medium, r2),
                    _ => pick(&g.small, r2),
                }
            } else if dens > 0.0 {
                match r1 {
                    x if x < 0.25 => pick(&g.big, r2),
                    x if x < 0.55 => pick(&g.medium, r2),
                    x if x < 0.85 => pick(&g.small, r2),
                    _ => pick(&g.sapling, r2),
                }
            } else {
                match r1 {
                    x if x < 0.35 => pick(&g.medium, r2),
                    x if x < 0.65 => pick(&g.small, r2),
                    x if x < 0.85 => pick(&g.big, r2),
                    _ => pick(&g.sapling, r2),
                }
            };
            let scale = 0.85 + 0.3 * rnd() as f32;
            let yaw = rnd() * std::f64::consts::TAU;
            let q = DQuat::from_rotation_arc(DVec3::Y, dir) * DQuat::from_rotation_y(yaw);
            out.push(Instance {
                pos: dir * (RADIUS + ground - 0.15 * scale as f64),
                scale,
                quat: [q.x as f32, q.y as f32, q.z as f32, q.w as f32],
                species,
            });
        }
    }
    out
}

struct Cell {
    trees: Option<Arc<Vec<Instance>>>,
    pending: bool,
    last_used: u64,
}

/// One instanced draw: `count` instances of `species` at `lod`, from `first`.
#[derive(Clone, Copy)]
pub struct Bucket {
    pub species: u8,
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
    pub trees: usize,
    /// Visible cells whose trees are not generated yet.
    pub missing: usize,
}

pub struct Trees {
    heights: Vec<f32>,
    cells: FxHashMap<TileKey, Cell>,
    job_tx: Option<Sender<(TileKey, f64)>>,
    done_rx: Receiver<(TileKey, f64, Vec<Instance>)>,
    workers: Vec<std::thread::JoinHandle<()>>,
    in_flight: usize,
    sea: f64,
    frame: u64,
    /// Per (species, LOD, shadow only): (cascades reached: bit mask, LOD drawn in each
    /// cascade: 2 bits per cascade, instance).
    lists: Vec<Vec<(u8, u8, TreeInstance)>>,
    /// Cells received so far (shadow maps drawn before a change miss its trees).
    pub generation: u64,
    /// Scratch: one cascade's casters of one species, per LOD.
    by_lod: [Vec<TreeInstance>; LODS],
    pub stats: Stats,
}

impl Trees {
    pub fn new(species: &[Species]) -> Self {
        let mut g = Groups::default();
        for (i, s) in species.iter().enumerate() {
            let i = i as u8;
            let n = s.name.to_lowercase();
            if n.contains("large") {
                g.large.push(i)
            } else if n.contains("big") {
                g.big.push(i)
            } else if n.contains("medium") {
                g.medium.push(i)
            } else if n.contains("small") {
                g.small.push(i)
            } else {
                g.sapling.push(i)
            }
        }
        // Any empty class falls back to every species.
        let all: Vec<u8> = (0..species.len() as u8).collect();
        for v in [&mut g.large, &mut g.big, &mut g.medium, &mut g.small, &mut g.sapling] {
            if v.is_empty() {
                *v = all.clone();
            }
        }
        let (job_tx, job_rx) = crossbeam_channel::unbounded::<(TileKey, f64)>();
        let (done_tx, done_rx) = crossbeam_channel::unbounded();
        let workers = (0..2)
            .map(|w| {
                let (rx, tx, g) = (job_rx.clone(), done_tx.clone(), g.clone());
                std::thread::Builder::new()
                    .name(format!("trees-{w}"))
                    .spawn(move || {
                        while let Ok((key, sea)) = rx.recv() {
                            if tx.send((key, sea, gen_cell(key, sea, &g))).is_err() {
                                break;
                            }
                        }
                    })
                    .unwrap()
            })
            .collect();
        Trees {
            heights: species.iter().map(|s| s.height).collect(),
            cells: FxHashMap::default(),
            job_tx: Some(job_tx),
            done_rx,
            workers,
            in_flight: 0,
            sea: f64::NAN,
            frame: 0,
            lists: vec![Vec::new(); species.len() * LODS * 2],
            by_lod: Default::default(),
            generation: 0,
            stats: Stats::default(),
        }
    }

}

/// Visible 32 m cells from the terrain tiles drawn this frame, with their distance and
/// whether they are on screen (else their props only cast shadows on screen). Shared by
/// trees and rocks: `max_dist`, `pad` (m, added to the cell radius: tallest prop) and
/// `sweep` (m, longest shadow cast away from the sun).
pub fn visible_cells(
    v: &View,
    tiles: &[(TileKey, (DVec3, f64), bool)],
    max_dist: f64,
    pad: f64,
    sweep: f64,
) -> Vec<(TileKey, f64, bool)> {
    {
        let half_y = v.tan_half_fov_y.atan();
        let half_x = (v.tan_half_fov_y * v.aspect).atan();
        let planes = [
            v.right * half_x.cos() + v.fwd * half_x.sin(),
            -v.right * half_x.cos() + v.fwd * half_x.sin(),
            v.up * half_y.cos() + v.fwd * half_y.sin(),
            -v.up * half_y.cos() + v.fwd * half_y.sin(),
        ];
        let span = (mesh::TILE_Q << CELL_LEVEL) as f64;
        let cell_r = span * VOXEL * 0.75 + pad; // cell half-diagonal + tallest prop
        let mut seen: FxHashMap<TileKey, usize> = FxHashMap::default();
        let mut out: Vec<(TileKey, f64, bool)> = Vec::new();
        let mut consider = |key: TileKey, c: DVec3| {
            let d = (c - v.pos).length();
            if d - cell_r > max_dist {
                return;
            }
            let mut screen = true;
            for p in &planes {
                let e = p.dot(c - v.pos);
                if e < -cell_r {
                    // Swept away from the sun by the longest tree shadow.
                    if e + (-sweep * p.dot(v.sun)).max(0.0) < -cell_r {
                        return;
                    }
                    screen = false;
                }
            }
            match seen.get(&key) {
                Some(&i) => out[i].2 |= screen,
                None => {
                    seen.insert(key, out.len());
                    out.push((key, d, screen));
                }
            }
        };
        for &(key, (c, r), _) in tiles {
            if (c - v.pos).length() - r > max_dist || key.level > 8 {
                continue;
            }
            let radius = c.length();
            let cell_center = |k: TileKey| {
                let (x0, x1, y0, y1) = k.extent();
                planet::face_dir(k.face as usize, (x0 + x1) as f64 * 0.5, (y0 + y1) as f64 * 0.5) * radius
            };
            if key.level <= CELL_LEVEL {
                let s = CELL_LEVEL - key.level;
                let k = TileKey { face: key.face, level: CELL_LEVEL, x: key.x >> s, y: key.y >> s };
                consider(k, cell_center(k));
            } else {
                let s = key.level - CELL_LEVEL;
                for dy in 0..(1u32 << s) {
                    for dx in 0..(1u32 << s) {
                        let k = TileKey { face: key.face, level: CELL_LEVEL, x: (key.x << s) + dx, y: (key.y << s) + dy };
                        if (k.x as i64) * (span as i64) < N && (k.y as i64) * (span as i64) < N {
                            consider(k, cell_center(k));
                        }
                    }
                }
            }
        }
        out
    }
}

impl Trees {
    /// Fill `out` with this frame's instances grouped in `buckets`. `reach[i]`: trees
    /// farther than this from the camera cannot shadow cascade i; `casts(center,
    /// radius)`: bit mask of the cascades a caster with this camera-relative bounding
    /// sphere lands in.
    pub fn update(
        &mut self,
        v: &View,
        tiles: &[(TileKey, (DVec3, f64), bool)],
        sea: f64,
        reach: &[f64; CASCADES],
        casts: impl Fn(DVec3, f64) -> u8,
        texel: &[f64; CASCADES],
        out: &mut Vec<TreeInstance>,
        buckets: &mut Vec<Bucket>,
    ) {
        self.frame += 1;
        if sea != self.sea {
            // Trees depend on the sea level (no trees on beaches / under water).
            self.sea = sea;
            self.cells.clear();
        }
        while let Ok((key, s, trees)) = self.done_rx.try_recv() {
            self.in_flight -= 1;
            self.generation += 1;
            if let Some(c) = self.cells.get_mut(&key) {
                c.pending = false;
                if s == self.sea {
                    c.trees = Some(Arc::new(trees));
                }
            }
        }

        let mut cells = visible_cells(v, tiles, MAX_DIST, 35.0, TREE_SWEEP);
        // Shadow maps are seen at their texel size: a cascade draws each tree at the
        // LOD the screen would use where a pixel is that big (the distance at which a
        // pixel spans one texel), never finer than on screen. Billboards only where
        // the screen uses them (a crossed card's shadow is not a tree's).
        let pixel = 2.0 * v.tan_half_fov_y / v.viewport_h; // rad per pixel
        let eq_dist: Vec<f64> = texel.iter().map(|t| t / pixel).collect();
        cells.sort_unstable_by(|a, b| a.1.total_cmp(&b.1)); // nearest first
        for l in &mut self.lists {
            l.clear();
        }
        let frame = self.frame;
        let mut trees = 0;
        let mut missing = 0;
        for &(key, _, screen) in &cells {
            let c = self.cells.entry(key).or_insert(Cell { trees: None, pending: false, last_used: 0 });
            c.last_used = frame;
            if c.trees.is_none() {
                missing += 1;
                if !c.pending && self.in_flight < 128 {
                    c.pending = true;
                    self.in_flight += 1;
                    self.job_tx.as_ref().unwrap().send((key, self.sea)).unwrap();
                }
                continue;
            }
            for t in c.trees.as_ref().unwrap().iter() {
                let rel = t.pos - v.pos;
                let d = rel.length();
                let size = (self.heights[t.species as usize] as f64 * t.scale as f64 / 16.0).clamp(0.25, 2.2);
                let lod = if d < LOD_DIST[0] * size {
                    0
                } else if d < LOD_DIST[1] * size {
                    1
                } else if d < LOD_DIST[2] * size {
                    2
                } else if d < MAX_DIST * size.min(1.0) {
                    3
                } else {
                    continue;
                };
                // Cascades it shadows: within reach, and its bounding sphere (trunk base
                // to crown top) in the cascade's box.
                let mut mask = 0u8;
                if d <= reach[CASCADES - 1] {
                    let h = self.heights[t.species as usize] as f64 * t.scale as f64;
                    let center = rel + t.pos.normalize() * (h * 0.5);
                    mask = casts(center, h * 0.6);
                    for (c, &r) in reach.iter().enumerate() {
                        if d > r {
                            mask &= !(1 << c);
                        }
                    }
                }
                if !screen && mask == 0 {
                    continue;
                }
                trees += screen as usize;
                let mut slods = 0u8;
                for (c, &e) in eq_dist.iter().enumerate() {
                    let tl = if e < LOD_DIST[0] * size {
                        0
                    } else if e < LOD_DIST[1] * size {
                        1
                    } else {
                        2
                    };
                    slods |= (lod.max(tl) as u8) << (2 * c);
                }
                let inst = TreeInstance { pos_scale: [rel.x as f32, rel.y as f32, rel.z as f32, t.scale], quat: t.quat };
                self.lists[(t.species as usize * LODS + lod) * 2 + !screen as usize].push((mask, slods, inst));
            }
        }

        // On-screen instances once; then, per cascade, the casters that land in it
        // (each cascade draws only its own list, not every tree within its reach).
        out.clear();
        buckets.clear();
        let nsl = self.lists.len() / 2;
        for sl in 0..nsl {
            let l = &self.lists[sl * 2];
            let n = l.len().min(MAX_INSTANCES - out.len());
            if n == 0 {
                continue;
            }
            buckets.push(Bucket {
                species: (sl / LODS) as u8,
                lod: (sl % LODS) as u8,
                first: out.len() as u32,
                count: n as u32,
                screen: true,
                cascade: [0; CASCADES],
            });
            out.extend(l[..n].iter().map(|e| e.2));
        }
        let nsp = nsl / LODS;
        for c in 0..CASCADES {
            for sp in 0..nsp {
                for b in &mut self.by_lod {
                    b.clear();
                }
                for l in &self.lists[sp * LODS * 2..(sp + 1) * LODS * 2] {
                    for e in l.iter().filter(|e| e.0 & (1 << c) != 0) {
                        self.by_lod[((e.1 >> (2 * c)) & 3) as usize].push(e.2);
                    }
                }
                for (lod, b) in self.by_lod.iter().enumerate() {
                    let n = b.len().min(MAX_INSTANCES - out.len());
                    if n == 0 {
                        continue;
                    }
                    let mut cascade = [0; CASCADES];
                    cascade[c] = n as u32;
                    buckets.push(Bucket { species: sp as u8, lod: lod as u8, first: out.len() as u32, count: n as u32, screen: false, cascade });
                    out.extend_from_slice(&b[..n]);
                }
            }
        }

        if frame % 60 == 0 {
            self.cells.retain(|_, c| c.pending || c.last_used + 300 > frame);
        }
        self.stats = Stats { trees, missing };
    }
}

impl Drop for Trees {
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
    fn placement_is_deterministic_and_on_land() {
        let g = Groups { large: vec![0], big: vec![1], medium: vec![2], small: vec![3], sapling: vec![4] };
        let mut total = 0;
        for i in 0..400u32 {
            let key = TileKey { face: (i % 6) as u8, level: CELL_LEVEL, x: 1000 + i * 7, y: 900 + i * 3 };
            let a = gen_cell(key, 0.0, &g);
            let b = gen_cell(key, 0.0, &g);
            assert_eq!(a.len(), b.len());
            for t in &a {
                let alt = t.pos.length() - RADIUS;
                assert!(alt > 3.0, "tree at {alt} m");
            }
            total += a.len();
        }
        assert!(total > 0);
    }
}

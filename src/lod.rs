//! Quadtree LOD over the 6 cube faces, tile cache, GPU slot arenas and the worker pool.
//!
//! - Split criterion: projected quad size in pixels; regions with moved corners refine
//!   down to real voxels.
//! - Bounds: each tile knows the height range of its relief (measured when it was
//!   built); children inherit their parent's quadrant range plus the amplitude of the
//!   octaves the parent could not see. Culling: frustum + horizon, in f64, and tiles
//!   the haze hides completely (`haze.rs`).
//! - A node is refined only once *all* its visible children are resident, so there are
//!   never holes nor overlaps while tiles stream in.
//! - Workers mesh directly into a persistently mapped GPU arena of fixed-size slots;
//!   slots are recycled only once no in-flight frame uses them.

use crate::haze::Haze;
use crate::mesh::{self, BuildInfo, ROOT_LEVEL, TILE_VERTS, TileKey, Vertex};
use crate::planet::{self, Edits, FACES, N, RADIUS, VOXEL};
use crate::shadow::TERRAIN_SWEEP;
use crate::terrain::Terrain;
use crossbeam_channel::{Receiver, Sender};
use glam::DVec3;
use rustc_hash::FxHashMap;
use std::sync::{Arc, RwLock};

pub const FRAMES_IN_FLIGHT: u64 = 2;
/// Regions with moved corners refine until one voxel is bigger than this on screen.
pub const EDIT_VOXEL_PX: f64 = 2.0;
/// Voxel tiles closer than this get the tessellated (displaced) pipeline.
pub const DISPLACE_RANGE: f64 = 12.0;
/// Highest wave crest + swash above mean sea level (m), see water.frag / terrain.vert.
pub const WAVE_MARGIN: f64 = 1.5;

/// Per-draw data read by the vertex shader (std430, 64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct TileGpu {
    pub offset: [f32; 3], // tile origin - camera (computed in f64)
    pub step: f32,        // voxels per quad
    pub origin: [i32; 2], // absolute voxel index of the tile corner (exact)
    pub face: i32,
    pub base_vertex: i32,
    pub limit: [f32; 2], // face end relative to tile origin (clamping)
    pub _pad: [f32; 2],
    /// xyz: unit direction of the tile origin, w: its altitude (m). Lets the shader
    /// get a vertex's altitude to < 1 mm without f32 planet-scale coordinates.
    pub up_alt: [f32; 4],
}

#[derive(Clone, Copy)]
struct SendPtr<T>(*mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

struct Job {
    key: TileKey,
    slot: u32,
    generation: u32,
}
struct Done {
    key: TileKey,
    slot: u32,
    generation: u32,
    info: BuildInfo,
}

#[derive(Clone, Copy)]
struct Ready {
    slot: u32,
    center: DVec3,
}

struct Entry {
    ready: Option<Ready>,
    pending: Option<(u32, u32)>,
    dirty: bool,
    last_used: u64,
    h: (f64, f64),
    quads: Option<[(f64, f64); 4]>,
    bounds: (DVec3, f64),
}

pub struct View {
    pub pos: DVec3,
    pub fwd: DVec3,
    pub right: DVec3,
    pub up: DVec3,
    pub tan_half_fov_y: f64,
    pub aspect: f64,
    pub viewport_h: f64,
    /// Unit vector toward the sun.
    pub sun: DVec3,
    /// Shadow range (m): beyond, off-screen tiles are not kept as shadow casters.
    pub shadow_far: f64,
    /// Haze: tiles it hides completely are not drawn.
    pub haze: Haze,
}

#[derive(Default, Clone, Copy)]
pub struct Stats {
    pub drawn: usize,
    pub water: usize,
    pub cached: usize,
    pub in_flight: usize,
    pub queued: usize,
    pub requested: usize,
    pub finest_level: u8,
}

struct Ctx {
    pos: DVec3,
    planes: [DVec3; 5],
    horizon: Option<f64>,
    occluder: f64,
    cam_dir: DVec3,
    proj_scale: f64,
    sun: DVec3,
    shadow_far: f64,
    haze: Haze,
    /// Camera altitude above sea level (m).
    cam_alt: f64,
}

/// Why a tile is drawn: on screen, or only as a shadow caster (its shadow is on
/// screen, the tile itself is not, e.g. a hill behind the camera).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Vis {
    None,
    Shadow,
    Screen,
}

/// A pool of fixed-size slots with deferred (frame-fenced) recycling.
struct Pool {
    free: Vec<u32>,
    deferred: Vec<(u64, u32)>,
    count: u32,
}

impl Pool {
    /// Slots [first, first + count) of the shared arena.
    fn new(first: u32, count: u32) -> Self {
        Pool { free: (first..first + count).rev().collect(), deferred: Vec::new(), count }
    }
    fn recycle(&mut self, frame: u64) {
        let free = &mut self.free;
        self.deferred.retain(|&(lu, slot)| {
            if lu + FRAMES_IN_FLIGHT <= frame {
                free.push(slot);
                false
            } else {
                true
            }
        });
    }
}

pub struct Lod {
    tiles: FxHashMap<TileKey, Entry>,
    pool: Pool,
    pub planet: u8,
    pub terrain: &'static Terrain,
    /// Every quadtree node (all levels, all faces) containing a moved corner: those
    /// regions refine to real voxels; elsewhere voxel borders are interpolated exactly
    /// inside coarser quads anyway.
    edited: rustc_hash::FxHashSet<TileKey>,
    job_tx: Option<Sender<Job>>,
    workers: Vec<std::thread::JoinHandle<()>>,
    done_rx: Receiver<Done>,
    in_flight: usize,
    max_in_flight: usize,
    generation: u32,
    requests: Vec<(f64, TileKey)>,
    pub edits: Arc<RwLock<Edits>>,
    pub threshold_px: f64,
    /// Sea level (m): tiles whose relief dips below it also get a water draw.
    pub sea_level: f64,
    /// Tiles drawn this frame with their bounding spheres and whether they are on
    /// screen (else shadow casters only), in the order of the draws.
    pub drawn: Vec<(TileKey, (DVec3, f64), bool)>,
    pub frame: u64,
    pub stats: Stats,
}

impl Lod {
    /// # Safety
    /// `arena` must point to `slot_count * TILE_VERTS` vertices of mapped memory that
    /// outlives this object.
    /// `planet`: id written into every tile (shaders pick materials, atmosphere and
    /// frame from it); `terrain`: that planet's relief; slots [slot_first,
    /// slot_first + slot_count) of the shared arena belong to this planet.
    pub unsafe fn new(arena: *mut Vertex, slot_first: u32, slot_count: u32, planet: u8, terrain: &'static Terrain) -> Self {
        let edits = Arc::new(RwLock::new(Edits::default()));
        let (job_tx, job_rx) = crossbeam_channel::unbounded::<Job>();
        let (done_tx, done_rx) = crossbeam_channel::unbounded::<Done>();
        let workers = std::thread::available_parallelism().map_or(4, |n| n.get()).saturating_sub(1).max(1);
        let ptr = SendPtr(arena);
        let mut handles = Vec::new();
        for w in 0..workers {
            let rx = job_rx.clone();
            let tx = done_tx.clone();
            let edits = edits.clone();
            handles.push(
                std::thread::Builder::new()
                    .name(format!("mesher-{w}"))
                    .spawn(move || {
                        let ptr = ptr;
                        while let Ok(job) = rx.recv() {
                            // SAFETY: the slot is owned exclusively by this job until Done.
                            let out = unsafe {
                                std::slice::from_raw_parts_mut(ptr.0.add(job.slot as usize * TILE_VERTS), TILE_VERTS)
                            };
                            let info = {
                                let e = edits.read().unwrap();
                                mesh::build_tile(job.key, &e, terrain, out)
                            };
                            let done = Done { key: job.key, slot: job.slot, generation: job.generation, info };
                            if tx.send(done).is_err() {
                                break;
                            }
                        }
                    })
                    .unwrap(),
            );
        }
        Lod {
            tiles: FxHashMap::default(),
            pool: Pool::new(slot_first, slot_count),
            planet,
            terrain,
            edited: Default::default(),
            job_tx: Some(job_tx),
            workers: handles,
            done_rx,
            in_flight: 0,
            max_in_flight: workers * 4,
            generation: 0,
            requests: Vec::new(),
            edits,
            threshold_px: 12.0,
            sea_level: 0.0,
            drawn: Vec::new(),
            frame: 0,
            stats: Stats::default(),
        }
    }

    /// Bounding sphere of a tile whose relief lies in `h` (metres).
    fn bounds_of(key: TileKey, h: (f64, f64)) -> (DVec3, f64) {
        let (x0, x1, y0, y1) = key.extent();
        let f = key.face as usize;
        let d = |i, j| planet::node_dir(planet::face_to_cube(f, i, j), None);
        let (xm, ym) = ((x0 + x1) / 2, (y0 + y1) / 2);
        let c = d(xm, ym) * (RADIUS + (h.0 + h.1) * 0.5);
        let mut r: f64 = 0.0;
        for (i, j) in [(x0, y0), (x1, y0), (x0, y1), (x1, y1), (xm, y0), (xm, y1), (x0, ym), (x1, ym), (xm, ym)] {
            let dir = d(i, j);
            r = r.max((dir * (RADIUS + h.0) - c).length()).max((dir * (RADIUS + h.1) - c).length());
        }
        (c, r * 1.01 + VOXEL)
    }

    fn entry(&mut self, key: TileKey) -> &mut Entry {
        if !self.tiles.contains_key(&key) {
            // Inherit the parent's height range for this quadrant, widened by the
            // relief of octaves too short for the parent to have sampled.
            let t = self.terrain;
            let h = if key.level >= ROOT_LEVEL {
                (t.h_min, t.h_max)
            } else {
                let parent = TileKey { face: key.face, level: key.level + 1, x: key.x / 2, y: key.y / 2 };
                match self.tiles.get(&parent) {
                    Some(p) => {
                        let r = p.quads.map_or(p.h, |q| q[key.quadrant()]);
                        let m = t.amplitude_below(16.0 * parent.step() as f64 * VOXEL);
                        (r.0 - m, r.1 + m)
                    }
                    None => (t.h_min, t.h_max),
                }
            };
            self.tiles.insert(
                key,
                Entry { ready: None, pending: None, dirty: false, last_used: 0, h, quads: None, bounds: Self::bounds_of(key, h) },
            );
        }
        self.tiles.get_mut(&key).unwrap()
    }

    fn visible(ctx: &Ctx, (c, r): (DVec3, f64)) -> Vis {
        let v = c - ctx.pos;
        let mut vis = Vis::Screen;
        for p in &ctx.planes {
            let d = p.dot(v);
            if d < -r {
                // Its shadow, the tile swept away from the sun, may still be on screen.
                if d + (-TERRAIN_SWEEP * p.dot(ctx.sun)).max(0.0) < -r || v.length() - r > ctx.shadow_far + TERRAIN_SWEEP {
                    return Vis::None;
                }
                vis = Vis::Shadow;
            }
        }
        if let Some(theta_h) = ctx.horizon {
            // Occluder: sphere at the lowest possible relief. The tile can peek over
            // the horizon up to the top of its bounding sphere.
            let cl = c.length();
            let top = cl + r;
            let theta_extra = if top > ctx.occluder { (ctx.occluder / top).acos() } else { 0.0 };
            let alpha = (r / cl).min(1.0).asin();
            let theta_c = (c.dot(ctx.cam_dir) / cl).clamp(-1.0, 1.0).acos();
            if theta_c - alpha > theta_h + theta_extra {
                return Vis::None;
            }
        }
        vis
    }

    /// Frustum, horizon, then haze: a tile hidden behind opaque air is not drawn on
    /// screen (the sky shows the same haze there); within the shadow range it is kept
    /// as a shadow caster for visible ground. Tiles entirely under the sea are left
    /// alone: their water surface may be nearer than the tile itself.
    fn visibility(&self, ctx: &Ctx, key: TileKey) -> Vis {
        let e = &self.tiles[&key];
        let (c, r) = e.bounds;
        let vis = Self::visible(ctx, e.bounds);
        if vis != Vis::Screen || e.h.1 < self.sea_level + WAVE_MARGIN {
            return vis;
        }
        let dist = (c - ctx.pos).length() - r;
        if !ctx.haze.hides(dist, ctx.cam_alt.max(c.length() + r - RADIUS)) {
            return vis;
        }
        if dist > ctx.shadow_far + TERRAIN_SWEEP { Vis::None } else { Vis::Shadow }
    }

    fn error_px(ctx: &Ctx, key: TileKey, (c, r): (DVec3, f64)) -> f64 {
        let d = ((c - ctx.pos).length() - r).max(1e-4);
        key.step() as f64 * VOXEL * ctx.proj_scale / d
    }

    /// Register a moved corner: refine its region, and mark every voxel tile that
    /// samples it (or uses it for normals) dirty. Coarse tiles do not show corner edits
    /// (they are sub-pixel there).
    pub fn invalidate_node(&mut self, c: [i64; 3]) {
        for (fi, f) in FACES.iter().enumerate() {
            if c[f.n] != if f.n_pos { N } else { 0 } {
                continue;
            }
            for (di, dj) in [(-1i64, -1i64), (-1, 0), (0, -1), (0, 0)] {
                let (i, j) = (c[f.u] + di, c[f.v] + dj);
                if !(0..N).contains(&i) || !(0..N).contains(&j) {
                    continue;
                }
                for level in 0..=ROOT_LEVEL {
                    let span = mesh::TILE_Q << level;
                    self.edited.insert(TileKey { face: fi as u8, level, x: (i / span) as u32, y: (j / span) as u32 });
                }
            }
        }
        for (key, e) in self.tiles.iter_mut() {
            if key.level != 0 || (e.ready.is_none() && e.pending.is_none()) {
                continue;
            }
            let f = FACES[key.face as usize];
            let fixed = if f.n_pos { N } else { 0 };
            let (x0, _, y0, _) = key.extent();
            if (c[f.n] - fixed).abs() <= 1 && (x0 - 1..=x0 + 33).contains(&c[f.u]) && (y0 - 1..=y0 + 33).contains(&c[f.v]) {
                e.dirty = true;
            }
        }
    }

    pub fn invalidate_all(&mut self) {
        self.edited.clear();
        for (k, e) in self.tiles.iter_mut() {
            if k.level == 0 {
                e.dirty = true;
            }
        }
    }

    fn collect_done(&mut self) {
        while let Ok(d) = self.done_rx.try_recv() {
            self.in_flight -= 1;
            let frame = self.frame;
            match self.tiles.get_mut(&d.key) {
                Some(e) if e.pending == Some((d.slot, d.generation)) => {
                    e.pending = None;
                    if let Some(old) = e.ready.replace(Ready { slot: d.slot, center: d.info.center }) {
                        let lu = e.last_used.max(frame.saturating_sub(1));
                        self.pool.deferred.push((lu, old.slot));
                    }
                    e.h = d.info.h;
                    e.quads = Some(d.info.quads);
                    e.bounds = Self::bounds_of(d.key, e.h);
                }
                _ => self.pool.free.push(d.slot), // never drawn: reusable now
            }
        }
    }

    fn evict(&mut self) {
        let f = self.frame;
        if f % 64 == 0 {
            // Bounds-only entries that went cold.
            self.tiles.retain(|_, e| e.ready.is_some() || e.pending.is_some() || e.last_used + 240 > f);
        }
        let count = self.pool.count as usize;
        if self.pool.free.len() >= count / 4 {
            return;
        }
        let mut cand: Vec<(u64, TileKey)> = self
            .tiles
            .iter()
            .filter(|(k, e)| e.ready.is_some() && e.pending.is_none() && e.last_used + 2 < f && k.level < ROOT_LEVEL)
            .map(|(k, e)| (e.last_used, *k))
            .collect();
        cand.sort_unstable_by_key(|c| c.0);
        let want = (count / 2).saturating_sub(self.pool.free.len());
        for (_, k) in cand.into_iter().take(want) {
            if let Some(e) = self.tiles.remove(&k) {
                self.pool.deferred.push((e.last_used, e.ready.unwrap().slot));
            }
        }
    }

    fn touch(&mut self, key: TileKey, prio: f64) -> bool {
        let frame = self.frame;
        let e = self.entry(key);
        e.last_used = frame;
        let ready = e.ready.is_some();
        if (!ready || e.dirty) && e.pending.is_none() {
            // Dirty tiles that are on screen get top priority.
            self.requests.push((if ready { 1e12 } else { prio }, key));
        }
        ready
    }

    fn wants_split(&self, key: TileKey, err: f64) -> bool {
        key.level > 0
            && (err > self.threshold_px || (err / key.step() as f64 > EDIT_VOXEL_PX && self.edited.contains(&key)))
    }

    fn visit(&mut self, ctx: &Ctx, key: TileKey, out: &mut Vec<(TileKey, Ready, f64, bool, bool)>) {
        let b = self.entry(key).bounds;
        let vis = self.visibility(ctx, key);
        if vis == Vis::None {
            return;
        }
        let err = Self::error_px(ctx, key, b);
        let ready = self.touch(key, err);
        if self.wants_split(key, err) {
            let mut kids = [key; 4];
            let mut nk = 0;
            let mut all = true;
            for k in key.children() {
                let kb = self.entry(k).bounds;
                if self.visibility(ctx, k) == Vis::None {
                    continue;
                }
                let kerr = Self::error_px(ctx, k, kb);
                all &= self.touch(k, kerr);
                kids[nk] = k;
                nk += 1;
            }
            if all {
                for &k in &kids[..nk] {
                    self.visit(ctx, k, out);
                }
                return;
            }
        }
        if ready {
            let e = &self.tiles[&key];
            let screen = vis == Vis::Screen;
            let near = screen && key.level == 0 && (e.bounds.0 - ctx.pos).length() - e.bounds.1 < DISPLACE_RANGE;
            out.push((key, e.ready.unwrap(), e.h.0, near, screen));
        }
    }

    fn dispatch(&mut self) {
        self.requests.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let reqs = std::mem::take(&mut self.requests);
        let mut queued = 0;
        for &(_, key) in &reqs {
            if self.in_flight >= self.max_in_flight {
                queued += 1;
                continue;
            }
            let Some(e) = self.tiles.get_mut(&key) else { continue };
            if e.pending.is_some() {
                continue;
            }
            let Some(slot) = self.pool.free.pop() else {
                queued += 1;
                continue;
            };
            self.generation = self.generation.wrapping_add(1);
            e.pending = Some((slot, self.generation));
            e.dirty = false;
            self.in_flight += 1;
            self.job_tx.as_ref().unwrap().send(Job { key, slot, generation: self.generation }).unwrap();
        }
        self.stats.requested = reqs.len();
        self.stats.queued = queued;
        self.requests = reqs;
        self.requests.clear();
    }

    /// Select, request and emit the tiles to draw this frame (plain tiles first, then
    /// the voxel tiles near enough to be tessellated and displaced, then the tiles
    /// that are only shadow casters), plus the subset (indices into `out_gpu`) that
    /// reaches below sea level and needs a water draw.
    /// Returns the number of plain on-screen draws and of all on-screen draws.
    pub fn update(&mut self, v: &View, out_gpu: &mut Vec<TileGpu>, out_slots: &mut Vec<u32>, out_water: &mut Vec<u32>) -> (usize, usize) {
        self.frame += 1;
        self.collect_done();
        self.pool.recycle(self.frame);
        self.evict();

        let half_y = v.tan_half_fov_y.atan();
        let half_x = (v.tan_half_fov_y * v.aspect).atan();
        let (cx, sx) = (half_x.cos(), half_x.sin());
        let (cy, sy) = (half_y.cos(), half_y.sin());
        let cam_dist = v.pos.length();
        let occluder = RADIUS + self.terrain.h_min;
        let ctx = Ctx {
            pos: v.pos,
            planes: [
                v.right * cx + v.fwd * sx,
                -v.right * cx + v.fwd * sx,
                v.up * cy + v.fwd * sy,
                -v.up * cy + v.fwd * sy,
                v.fwd,
            ],
            horizon: (cam_dist > occluder).then(|| (occluder / cam_dist).acos()),
            occluder,
            cam_dir: v.pos / cam_dist,
            proj_scale: v.viewport_h * 0.5 / v.tan_half_fov_y,
            sun: v.sun,
            shadow_far: v.shadow_far,
            haze: v.haze,
            cam_alt: cam_dist - RADIUS,
        };

        let mut draws = Vec::with_capacity(1024);
        for face in 0..6u8 {
            self.visit(&ctx, TileKey { face, level: ROOT_LEVEL, x: 0, y: 0 }, &mut draws);
        }
        self.dispatch();

        draws.sort_unstable_by_key(|d| (!d.4, d.3));
        let n_coarse = draws.iter().filter(|d| d.4 && !d.3).count();
        let n_screen = draws.iter().filter(|d| d.4).count();
        out_gpu.clear();
        out_slots.clear();
        out_water.clear();
        self.drawn.clear();
        for d in &draws {
            self.drawn.push((d.0, self.tiles[&d.0].bounds, d.4));
        }
        let mut finest = ROOT_LEVEL;
        for (key, r, h_min, _, screen) in draws {
            finest = finest.min(key.level);
            // Margin: waves run up the beach above the mean sea level.
            if screen && h_min < self.sea_level + WAVE_MARGIN {
                out_water.push(out_gpu.len() as u32);
            }
            let c_len = r.center.length();
            let up = r.center / c_len;
            let (x0, _, y0, _) = key.extent();
            out_gpu.push(TileGpu {
                offset: (r.center - v.pos).as_vec3().to_array(),
                step: key.step() as f32,
                origin: [x0 as i32, y0 as i32],
                face: key.face as i32 + 8 * self.planet as i32, // shaders: face = z & 7, planet = z >> 3
                base_vertex: (r.slot as usize * TILE_VERTS) as i32,
                limit: [(N - x0) as f32, (N - y0) as f32],
                _pad: [0.0; 2],
                up_alt: [up.x as f32, up.y as f32, up.z as f32, (c_len - RADIUS) as f32],
            });
            out_slots.push(r.slot);
        }
        self.stats.drawn = out_gpu.len();
        self.stats.water = out_water.len();
        self.stats.cached = self.tiles.values().filter(|e| e.ready.is_some()).count();
        self.stats.in_flight = self.in_flight;
        self.stats.finest_level = finest;
        if std::env::var_os("LOD_DEBUG").is_some() && self.frame % 30 == 0 {
            let mut h = [0usize; 32];
            for t in out_gpu.iter() {
                h[(t.step as u64).trailing_zeros() as usize] += 1;
            }
            eprintln!("levels: {:?}", &h[..=ROOT_LEVEL as usize]);
        }
        (n_coarse, n_screen)
    }

    pub fn idle(&self) -> bool {
        self.in_flight == 0 && self.stats.requested == 0
    }
}

impl Drop for Lod {
    fn drop(&mut self) {
        // Workers write into GPU-mapped memory: join them before the arenas go away.
        self.job_tx = None;
        while self.done_rx.try_recv().is_ok() {}
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

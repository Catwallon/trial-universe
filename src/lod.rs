//! Quadtree LOD over the 6 cube faces, tile cache, GPU slot arena and the worker pool.
//!
//! - Split criterion: projected quad size in pixels (screen-space error).
//! - Culling: frustum + horizon (conservative), on bounding spheres in f64.
//! - A node is refined only once *all* its visible children are resident, so there are
//!   never holes nor overlaps while tiles stream in.
//! - Workers mesh directly into a persistently mapped GPU arena of fixed-size slots
//!   (no intermediate copy); slots are recycled only once no in-flight frame uses them.

use crate::mesh::{self, ROOT_LEVEL, TILE_VERTS, TileKey, Vertex};
use crate::planet::{self, Edits, FACES, N, RADIUS, VOXEL};
use crossbeam_channel::{Receiver, Sender};
use glam::DVec3;
use rustc_hash::FxHashMap;
use std::sync::{Arc, RwLock};

pub const FRAMES_IN_FLIGHT: u64 = 2;

/// Per-draw data read by the vertex shader (std430, 48 bytes).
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
}

#[derive(Clone, Copy)]
struct SendPtr(*mut Vertex);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

struct Job {
    key: TileKey,
    slot: u32,
    generation: u32,
}
struct Done {
    key: TileKey,
    slot: u32,
    generation: u32,
    center: DVec3,
}

struct Entry {
    ready: Option<(u32, DVec3)>,
    pending: Option<(u32, u32)>,
    dirty: bool,
    last_used: u64,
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
}

#[derive(Default, Clone, Copy)]
pub struct Stats {
    pub drawn: usize,
    pub cached: usize,
    pub in_flight: usize,
    pub queued: usize,
    pub requested: usize,
    pub free_slots: usize,
    pub finest_level: u8,
}

struct Ctx {
    pos: DVec3,
    planes: [DVec3; 5],
    horizon: Option<f64>, // cos-free form: angle to horizon
    cam_dir: DVec3,
    proj_scale: f64,
}

pub struct Lod {
    tiles: FxHashMap<TileKey, Entry>,
    free: Vec<u32>,
    deferred: Vec<(u64, u32)>,
    job_tx: Option<Sender<Job>>,
    workers: Vec<std::thread::JoinHandle<()>>,
    done_rx: Receiver<Done>,
    in_flight: usize,
    max_in_flight: usize,
    generation: u32,
    requests: Vec<(f64, TileKey)>,
    pub edits: Arc<RwLock<Edits>>,
    pub threshold_px: f64,
    pub frame: u64,
    pub stats: Stats,
    slot_count: u32,
    /// Every quadtree node (all levels, all faces) that contains a moved corner. Those
    /// regions refine down to real voxels; the untouched sphere can stay coarser since
    /// voxel borders are interpolated exactly inside a quad anyway.
    edited: rustc_hash::FxHashSet<TileKey>,
}

impl Lod {
    /// # Safety
    /// `arena` must point to `slot_count * TILE_VERTS` vertices of mapped memory that
    /// outlives this object.
    pub unsafe fn new(arena: *mut Vertex, slot_count: u32) -> Self {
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
            handles.push(std::thread::Builder::new()
                .name(format!("mesher-{w}"))
                .spawn(move || {
                    let ptr = ptr;
                    while let Ok(job) = rx.recv() {
                        // SAFETY: the slot is owned exclusively by this job until Done.
                        let out = unsafe {
                            std::slice::from_raw_parts_mut(ptr.0.add(job.slot as usize * TILE_VERTS), TILE_VERTS)
                        };
                        let center = {
                            let e = edits.read().unwrap();
                            mesh::build_tile(job.key, &e, out)
                        };
                        if tx.send(Done { key: job.key, slot: job.slot, generation: job.generation, center }).is_err() {
                            break;
                        }
                    }
                })
                .unwrap());
        }
        Lod {
            tiles: FxHashMap::default(),
            free: (0..slot_count).rev().collect(),
            deferred: Vec::new(),
            job_tx: Some(job_tx),
            workers: handles,
            done_rx,
            in_flight: 0,
            max_in_flight: workers * 6,
            generation: 0,
            requests: Vec::new(),
            edits,
            threshold_px: 12.0,
            frame: 0,
            stats: Stats::default(),
            slot_count,
            edited: Default::default(),
        }
    }

    fn bounds_of(key: TileKey) -> (DVec3, f64) {
        let (x0, x1, y0, y1) = key.extent();
        let f = key.face as usize;
        let p = |i, j| planet::node_position(planet::face_to_cube(f, i, j), 0, None);
        let c = p((x0 + x1) / 2, (y0 + y1) / 2);
        let mut r: f64 = 0.0;
        for (i, j) in [(x0, y0), (x1, y0), (x0, y1), (x1, y1), ((x0 + x1) / 2, y0), ((x0 + x1) / 2, y1), (x0, (y0 + y1) / 2), (x1, (y0 + y1) / 2)] {
            r = r.max((p(i, j) - c).length());
        }
        (c, r * 1.02 + mesh::skirt_depth(key.level) + VOXEL)
    }

    fn entry(&mut self, key: TileKey) -> &mut Entry {
        self.tiles.entry(key).or_insert_with(|| Entry {
            ready: None,
            pending: None,
            dirty: false,
            last_used: 0,
            bounds: Self::bounds_of(key),
        })
    }

    fn visible(ctx: &Ctx, (c, r): (DVec3, f64)) -> bool {
        let v = c - ctx.pos;
        if ctx.planes.iter().any(|p| p.dot(v) < -r) {
            return false;
        }
        if let Some(theta_h) = ctx.horizon {
            // The surface never rises above R + 0.25 voxel (skirts only go down), so the
            // bounding sphere is used for angular extent only, not for height.
            let cl = c.length();
            let theta_extra = ((RADIUS - VOXEL) / (RADIUS + VOXEL)).acos();
            let alpha = (r / cl).min(1.0).asin();
            let theta_c = (c.dot(ctx.cam_dir) / cl).clamp(-1.0, 1.0).acos();
            if theta_c - alpha > theta_h + theta_extra {
                return false;
            }
        }
        true
    }

    fn error_px(ctx: &Ctx, key: TileKey, (c, r): (DVec3, f64)) -> f64 {
        let d = ((c - ctx.pos).length() - r).max(1e-4);
        key.step() as f64 * VOXEL * ctx.proj_scale / d
    }

    fn release_slot(&mut self, last_used: u64, slot: u32) {
        self.deferred.push((last_used, slot));
    }

    /// Mark every cached tile that samples (or uses for normals) the given node as dirty.
    pub fn invalidate_node(&mut self, c: [i64; 3]) {
        // Register the node in the hot set for every face it lies on (edge nodes: 2).
        for (fi, f) in FACES.iter().enumerate() {
            if c[f.n] != if f.n_pos { N } else { 0 } {
                continue;
            }
            for di in [-1i64, 0, 1] {
                for dj in [-1i64, 0, 1] {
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
        }
        for (key, e) in self.tiles.iter_mut() {
            if e.ready.is_none() && e.pending.is_none() {
                continue;
            }
            let f = FACES[key.face as usize];
            let step = key.step();
            let fixed = if f.n_pos { N } else { 0 };
            let (x0, _, y0, _) = key.extent();
            let inside = (c[f.n] - fixed).abs() <= step
                && (x0 - step..=x0 + 33 * step).contains(&c[f.u])
                && (y0 - step..=y0 + 33 * step).contains(&c[f.v]);
            if inside {
                e.dirty = true;
            }
        }
    }

    pub fn invalidate_all(&mut self) {
        self.edited.clear();
        for e in self.tiles.values_mut() {
            e.dirty = true;
        }
    }

    fn collect_done(&mut self) {
        while let Ok(d) = self.done_rx.try_recv() {
            self.in_flight -= 1;
            let frame = self.frame;
            match self.tiles.get_mut(&d.key) {
                Some(e) if e.pending == Some((d.slot, d.generation)) => {
                    e.pending = None;
                    if let Some((old, _)) = e.ready.replace((d.slot, d.center)) {
                        let lu = e.last_used.max(frame.saturating_sub(1));
                        self.deferred.push((lu, old));
                    }
                }
                _ => self.free.push(d.slot), // never drawn: reusable immediately
            }
        }
    }

    fn recycle(&mut self) {
        let f = self.frame;
        let free = &mut self.free;
        self.deferred.retain(|&(lu, slot)| {
            if lu + FRAMES_IN_FLIGHT <= f {
                free.push(slot);
                false
            } else {
                true
            }
        });
    }

    fn evict(&mut self) {
        let low = self.slot_count as usize / 4;
        let f = self.frame;
        // Bounds-only entries that went cold.
        if f % 64 == 0 {
            self.tiles.retain(|_, e| e.ready.is_some() || e.pending.is_some() || e.last_used + 240 > f);
        }
        if self.free.len() >= low {
            return;
        }
        let mut cand: Vec<(u64, TileKey)> = self
            .tiles
            .iter()
            .filter(|(k, e)| e.ready.is_some() && e.pending.is_none() && e.last_used + 2 < f && k.level < ROOT_LEVEL)
            .map(|(k, e)| (e.last_used, *k))
            .collect();
        cand.sort_unstable_by_key(|c| c.0);
        let want = self.slot_count as usize / 2 - self.free.len();
        for (_, k) in cand.into_iter().take(want) {
            if let Some(e) = self.tiles.remove(&k) {
                let (slot, _) = e.ready.unwrap();
                self.release_slot(e.last_used, slot);
            }
        }
    }

    fn request(&mut self, key: TileKey, prio: f64) {
        self.requests.push((prio, key));
    }

    fn touch(&mut self, key: TileKey, prio: f64) -> bool {
        let frame = self.frame;
        let e = self.entry(key);
        e.last_used = frame;
        let ready = e.ready.is_some();
        let need = (e.ready.is_none() || e.dirty) && e.pending.is_none();
        if need {
            // Dirty tiles that are on screen get top priority.
            let p = if ready { 1e12 } else { prio };
            self.request(key, p);
        }
        ready
    }

    fn visit(&mut self, ctx: &Ctx, key: TileKey, out: &mut Vec<(TileKey, u32, DVec3)>) {
        let b = self.entry(key).bounds;
        if !Self::visible(ctx, b) {
            return;
        }
        let err = Self::error_px(ctx, key, b);
        let ready = self.touch(key, err);
        // Edited regions: refine until one voxel covers more than ~2 px.
        let split = err > self.threshold_px || (err > 2.0 * key.step() as f64 && self.edited.contains(&key));
        if key.level > 0 && split {
            let mut kids = [key; 4];
            let mut nk = 0;
            let mut all = true;
            for k in key.children() {
                let kb = self.entry(k).bounds;
                if !Self::visible(ctx, kb) {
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
            let (slot, center) = self.tiles[&key].ready.unwrap();
            out.push((key, slot, center));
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
            let Some(slot) = self.free.pop() else {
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
        self.requests = reqs;
        self.requests.clear();
        self.stats.queued = queued;
    }

    /// Select, request and emit the tiles to draw this frame.
    pub fn update(&mut self, v: &View, out_gpu: &mut Vec<TileGpu>, out_slots: &mut Vec<u32>) {
        self.frame += 1;
        self.collect_done();
        self.recycle();
        self.evict();

        let half_y = v.tan_half_fov_y.atan();
        let half_x = (v.tan_half_fov_y * v.aspect).atan();
        let (cx, sx) = (half_x.cos(), half_x.sin());
        let (cy, sy) = (half_y.cos(), half_y.sin());
        let cam_dist = v.pos.length();
        let r_min = RADIUS - VOXEL;
        let ctx = Ctx {
            pos: v.pos,
            planes: [
                v.right * cx + v.fwd * sx,
                -v.right * cx + v.fwd * sx,
                v.up * cy + v.fwd * sy,
                -v.up * cy + v.fwd * sy,
                v.fwd,
            ],
            horizon: (cam_dist > r_min).then(|| (r_min / cam_dist).acos()),
            cam_dir: v.pos / cam_dist,
            proj_scale: v.viewport_h * 0.5 / v.tan_half_fov_y,
        };

        let mut draws = Vec::with_capacity(1024);
        for face in 0..6u8 {
            self.visit(&ctx, TileKey { face, level: ROOT_LEVEL, x: 0, y: 0 }, &mut draws);
        }
        self.dispatch();

        out_gpu.clear();
        out_slots.clear();
        let mut finest = ROOT_LEVEL;
        for (key, slot, center) in draws {
            finest = finest.min(key.level);
            let (x0, _, y0, _) = key.extent();
            let off = center - v.pos;
            out_gpu.push(TileGpu {
                offset: off.as_vec3().to_array(),
                step: key.step() as f32,
                origin: [x0 as i32, y0 as i32],
                face: key.face as i32,
                base_vertex: (slot as usize * TILE_VERTS) as i32,
                limit: [(N - x0) as f32, (N - y0) as f32],
                _pad: [0.0; 2],
            });
            out_slots.push(slot);
        }
        self.stats.drawn = out_gpu.len();
        self.stats.cached = self.tiles.values().filter(|e| e.ready.is_some()).count();
        self.stats.in_flight = self.in_flight;
        self.stats.free_slots = self.free.len();
        self.stats.finest_level = finest;
        if std::env::var_os("LOD_DEBUG").is_some() && self.frame % 30 == 0 {
            let mut h = [0usize; 32];
            for t in out_gpu.iter() {
                h[(t.step as u64).trailing_zeros() as usize] += 1;
            }
            eprintln!("levels: {:?}", &h[..=ROOT_LEVEL as usize]);
        }
    }

    pub fn idle(&self) -> bool {
        self.in_flight == 0 && self.stats.requested == 0
    }
}

impl Drop for Lod {
    fn drop(&mut self) {
        // Workers write into GPU-mapped memory: join them before the arena goes away.
        self.job_tx = None;
        while self.done_rx.try_recv().is_ok() {}
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

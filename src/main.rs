mod camera;
mod clouds;
mod fields;
mod gpu;
mod haze;
mod lod;
mod materials;
mod mesh;
mod planet;
mod planets;
mod rocks;
mod shadow;
mod sun;
mod terrain;
mod trees;

use camera::Camera;
use glam::DVec3;
use gpu::{Gpu, Push, CloudPush};
use lod::{Lod, TileGpu, View};
use planet::{FACES, RADIUS, VOXEL};
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalSize};
use winit::event::{DeviceEvent, ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

const NUDGE: i32 = 16; // corner move per key press, in units of Q (127 = 0.25 voxel)

struct Args {
    preset: u32,
    screenshot: Option<PathBuf>,
    max_frames: u64,
    demo_edits: bool,
    bench: u64,
    still: bool,
    /// Cloud coverage offset (K / L), -1 clear sky … +1 overcast.
    clouds: f32,
    /// Extra camera pitch after the preset (degrees, + = up).
    pitch: f64,
    /// Weather visibility: index into `haze::CONDITIONS`.
    haze: usize,
    /// Solar time at the start camera (h).
    sun_hour: f64,
    /// Window size in physical pixels (default: 1600×900 logical).
    size: Option<(u32, u32)>,
}

fn parse_args() -> Args {
    let mut a = Args { preset: 1, screenshot: None, max_frames: 600, demo_edits: false, bench: 0, still: false, clouds: 0.0, pitch: 0.0, haze: 0, sun_hour: 14.5, size: None };
    let mut it = std::env::args().skip(1);
    while let Some(s) = it.next() {
        match s.as_str() {
            "--preset" => a.preset = it.next().and_then(|v| v.parse().ok()).unwrap_or(1),
            "--screenshot" => a.screenshot = it.next().map(PathBuf::from),
            "--bench" => a.bench = it.next().and_then(|v| v.parse().ok()).unwrap_or(600),
            "--still" => a.still = true,
            "--clouds" => a.clouds = it.next().and_then(|v| v.parse().ok()).unwrap_or(0.0),
            "--pitch" => a.pitch = it.next().and_then(|v| v.parse().ok()).unwrap_or(0.0),
            "--haze" => a.haze = it.next().and_then(|v| v.parse().ok()).unwrap_or(0) % haze::CONDITIONS.len(),
            "--demo-edits" => a.demo_edits = true,
            "--sun-hour" => a.sun_hour = it.next().and_then(|v| v.parse().ok()).unwrap_or(14.5),
            "--size" => {
                a.size = it.next().and_then(|v| {
                    let (w, h) = v.split_once('x')?;
                    Some((w.parse().ok()?, h.parse().ok()?))
                })
            }
            "--max-frames" => a.max_frames = it.next().and_then(|v| v.parse().ok()).unwrap_or(600),
            _ => eprintln!("unknown argument: {s}"),
        }
    }
    a
}

struct Target {
    planet: usize,
    face: usize,
    node: [i64; 3],
}

/// One planet's LOD output for this frame (planet-local, before merging).
#[derive(Default)]
struct Part {
    gpu: Vec<TileGpu>,
    slots: Vec<u32>,
    water: Vec<u32>,
    counts: (usize, usize),
}

struct App {
    args: Args,
    window: Option<Arc<Window>>,
    gpu: Option<Gpu>,
    /// One LOD per planet (planets::EARTH, planets::MARS).
    lods: Vec<Lod>,
    parts: [Part; planets::COUNT],
    cam: Camera,
    keys: HashSet<KeyCode>,
    grabbed: bool,
    /// Voxel borders: 0 off, 1 voxels, 2 voxels + 32/1024 blocks.
    /// Sun shadows (O toggles).
    shadows: bool,
    /// Weather: index into `haze::CONDITIONS` (V cycles).
    haze: usize,
    sun: sun::Sun,
    shadow_lists: [Vec<u32>; shadow::CASCADES],
    shadow_cache: shadow::ShadowCache,
    shadow_planet: usize,
    last: Instant,
    title_t: f64,
    frames_since_title: u32,
    frame: u64,
    idle_frames: u32,
    target: Option<Target>,
    want_shot: bool,
    draws: Vec<TileGpu>,
    slots: Vec<u32>,
    water: Vec<u32>,
    trees: Option<trees::Trees>,
    tree_inst: Vec<trees::TreeInstance>,
    tree_buckets: Vec<trees::Bucket>,
    rocks: Option<rocks::Rocks>,
    rock_inst: Vec<rocks::RockInstance>,
    rock_buckets: Vec<rocks::Bucket>,
    lod_us: f64,
    bench_start: Instant,
    frame_ms: Vec<f64>,
    gpu_frame_ms: Vec<f64>,
    gpu_mhz: Vec<f64>,
    /// Clock of the sea animation.
    start: Instant,
}

fn fmt_len(m: f64) -> String {
    if m >= 1000.0 {
        format!("{:.2} km", m / 1000.0)
    } else if m >= 1.0 {
        format!("{m:.2} m")
    } else if m >= 0.01 {
        format!("{:.1} cm", m * 100.0)
    } else {
        format!("{:.2} mm", m * 1000.0)
    }
}

impl App {
    fn set_grab(&mut self, on: bool) {
        let Some(w) = &self.window else { return };
        if on {
            let ok = w.set_cursor_grab(CursorGrabMode::Locked).or_else(|_| w.set_cursor_grab(CursorGrabMode::Confined));
            if ok.is_err() {
                return;
            }
        } else {
            let _ = w.set_cursor_grab(CursorGrabMode::None);
        }
        w.set_cursor_visible(!on);
        self.grabbed = on;
    }

    fn pick(&mut self) {
        // Sphere-trace the relief along the crosshair ray (step = 0.6 × height above
        // the relief, safe for slopes up to ~50°), then take the nearest lattice corner.
        let planet = self.cam.planet;
        let t = planets::terrain(planet);
        let (o, d) = (self.cam.local(), self.cam.fwd());
        self.target = None;
        let mut s = 0.0;
        for _ in 0..400 {
            let p = o + d * s;
            let r = p.length();
            let alt = r - RADIUS - t.height(p / r, 2.0 * VOXEL);
            if alt < 1e-4 {
                let (face, fi, fj) = planet::face_coords(p);
                let node = planet::face_to_cube(face, fi.round() as i64, fj.round() as i64);
                self.target = Some(Target { planet, face, node });
                return;
            }
            if r > RADIUS + t.h_max && p.dot(d) > 0.0 {
                return; // leaving the planet
            }
            s += alt * 0.6;
        }
    }

    fn edit(&mut self, key: KeyCode) {
        let Some(t) = &self.target else { return };
        let Some(lod) = self.lods.get_mut(t.planet) else { return };
        let f = FACES[t.face];
        let mut d = [0i32; 4];
        match key {
            KeyCode::KeyE => d[3] = NUDGE,
            KeyCode::KeyQ => d[3] = -NUDGE,
            KeyCode::ArrowRight => d[f.u] = NUDGE,
            KeyCode::ArrowLeft => d[f.u] = -NUDGE,
            KeyCode::ArrowUp => d[f.v] = NUDGE,
            KeyCode::ArrowDown => d[f.v] = -NUDGE,
            KeyCode::KeyR => {
                lod.edits.write().unwrap().reset(t.node, 0);
                lod.invalidate_node(t.node);
                return;
            }
            _ => return,
        }
        lod.edits.write().unwrap().nudge(t.node, 0, d);
        lod.invalidate_node(t.node);
    }

    /// Demo: deform a 13×13 patch of corners under the crosshair (bump + twist), each
    /// corner pushed to its 0.25-voxel limit at most.
    fn demo_edits(&mut self) {
        let Some(t) = &self.target else { return };
        let Some(lod) = self.lods.get_mut(t.planet) else { return };
        let f = FACES[t.face];
        let (ci, cj) = (t.node[f.u], t.node[f.v]);
        let mut touched = Vec::new();
        {
            let mut e = lod.edits.write().unwrap();
            for dj in -6i64..=6 {
                for di in -6i64..=6 {
                    let r = ((di * di + dj * dj) as f64).sqrt() / 6.0;
                    if r > 1.0 {
                        continue;
                    }
                    let c = planet::face_to_cube(t.face, ci + di, cj + dj);
                    let bump = ((1.0 - r) * 127.0) as i32;
                    let mut d = [0i32; 4];
                    d[3] = if (di + dj) % 2 == 0 { bump } else { -bump / 2 };
                    d[f.u] = (-dj as f64 / 6.0 * 127.0) as i32;
                    d[f.v] = (di as f64 / 6.0 * 127.0) as i32;
                    e.nudge(c, 0, d);
                    touched.push(c);
                }
            }
        }
        for c in touched {
            lod.invalidate_node(c);
        }
    }

    fn redraw(&mut self, el: &ActiveEventLoop) {
        let now = Instant::now();
        let raw_dt = (now - self.last).as_secs_f64();
        let dt = raw_dt.min(0.1);
        self.last = now;
        self.frame += 1;

        let k = |c| self.keys.contains(&c) as i32 as f64;
        let m = DVec3::new(
            k(KeyCode::KeyD) - k(KeyCode::KeyA),
            k(KeyCode::Space) - k(KeyCode::KeyC) - k(KeyCode::ControlLeft),
            k(KeyCode::KeyW) - k(KeyCode::KeyS),
        );
        let mut m = m;
        if self.args.bench > 0 && !self.args.still {
            m.z = 1.0; // fly forward continuously: worst case for streaming
        }
        let boost = self.keys.contains(&KeyCode::ShiftLeft);
        self.cam.update(m, boost, dt);
        self.pick();
        if self.args.demo_edits && self.frame == 2 {
            self.demo_edits();
        }

        let (Some(gpu), Some(window)) = (&mut self.gpu, &self.window) else { return };
        if self.lods.is_empty() {
            return;
        }
        if gpu.needs_resize {
            let s = window.inner_size();
            gpu.resize(s.width, s.height);
        }
        let (w, h) = gpu.extent();
        if w == 0 || h == 0 {
            return;
        }
        gpu.begin_frame();
        // The sun orbits the planet (frozen for screenshots and benchmarks: reproducible).
        if self.args.screenshot.is_none() && self.args.bench == 0 {
            self.sun.advance(dt);
        }
        let sun_d = self.sun.dir();
        let here = self.cam.planet;
        let sun = sun_d.as_vec3();
        let ideal = shadow::Cascades::new(
            &shadow::ViewParams {
                pos: self.cam.local(),
                fwd: self.cam.fwd(),
                tan_half_fov_y: (self.cam.fov_y * 0.5).tan(),
                aspect: w as f64 / h as f64,
                altitude: self.cam.altitude(),
            },
            sun_d,
        );
        // Cached cascades: only those due are rendered this frame (`refresh` bits).
        if here != self.shadow_planet || !self.shadows {
            self.shadow_cache.clear();
            self.shadow_planet = here;
        }
        let generation = self.trees.as_ref().map_or(0, |t| t.generation) + self.rocks.as_ref().map_or(0, |r| r.generation);
        let (cascades, refresh) = self.shadow_cache.update(&ideal, self.cam.local(), self.cam.fwd(), sun_d, generation);
        let refresh = if self.shadows { refresh } else { (1 << shadow::CASCADES) - 1 };
        // Each planet's LOD works in its own frame (camera relative to its centre); only
        // the camera's planet keeps off-screen tiles as shadow casters.
        let view_of = |p: usize| View {
            pos: self.cam.pos - planets::center(p),
            fwd: self.cam.fwd(),
            right: self.cam.right(),
            up: self.cam.up(),
            tan_half_fov_y: (self.cam.fov_y * 0.5).tan(),
            aspect: w as f64 / h as f64,
            viewport_h: h as f64,
            sun: sun_d,
            shadow_far: if self.shadows && p == here { cascades.far } else { -shadow::TERRAIN_SWEEP },
            haze: planets::haze(p, haze::CONDITIONS[self.haze]),
        };
        let t0 = Instant::now();
        for (p, lod) in self.lods.iter_mut().enumerate() {
            let part = &mut self.parts[p];
            part.counts = lod.update(&view_of(p), &mut part.gpu, &mut part.slots, &mut part.water);
        }
        // Merge, keeping the order the GPU expects: plain on-screen tiles of every planet,
        // then tessellated ones, then shadow-only ones. `index[p][i]`: merged position.
        self.draws.clear();
        self.slots.clear();
        self.water.clear();
        let mut index: [Vec<u32>; planets::COUNT] = Default::default();
        for (p, part) in self.parts.iter().enumerate() {
            index[p] = vec![0; part.gpu.len()];
        }
        for range in 0..3 {
            for (p, part) in self.parts.iter().enumerate() {
                let (nc, ns) = part.counts;
                let r = match range {
                    0 => 0..nc,
                    1 => nc..ns,
                    _ => ns..part.gpu.len(),
                };
                for i in r {
                    index[p][i] = self.draws.len() as u32;
                    self.draws.push(part.gpu[i]);
                    self.slots.push(part.slots[i]);
                }
            }
        }
        for (p, part) in self.parts.iter().enumerate() {
            self.water.extend(part.water.iter().map(|&i| index[p][i as usize]));
        }
        let n_coarse: usize = self.parts.iter().map(|p| p.counts.0).sum();
        let n_screen: usize = self.parts.iter().map(|p| p.counts.1).sum();
        let lod = &self.lods[here];
        let view = view_of(planets::EARTH);
        self.lod_us += t0.elapsed().as_secs_f64() * 1e6;
        if self.args.bench > 0 {
            self.frame_ms.push(raw_dt * 1e3);
            if self.frame == self.args.bench / 4 {
                // Steady state only: drop the start-up (streaming) frames.
                gpu.gpu_ms = [0.0; 13];
                gpu.gpu_frames = 0;
            }
            if self.frame > self.args.bench / 4 {
                self.gpu_frame_ms.push(gpu.gpu_last_ms);
                // GPU clock (Intel xe sysfs), to compare runs at different power states.
                if let Ok(f) = std::fs::read_to_string("/sys/class/drm/card0/device/tile0/gt0/freq0/act_freq") {
                    self.gpu_mhz.push(f.trim().parse().unwrap_or(0.0));
                }
            }
        }
        if self.args.bench > 0 && self.frame == self.args.bench {
            let secs = (now - self.bench_start).as_secs_f64();
            // Skip the first frames (streaming in from nothing).
            let mut ft: Vec<f64> = self.frame_ms[self.frame_ms.len() / 4..].to_vec();
            ft.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let pct = |q: f64| ft[((ft.len() - 1) as f64 * q) as usize];
            let g = gpu.gpu_frames.max(1) as f64;
            let mut gt = self.gpu_frame_ms.clone();
            gt.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let gp = |q: f64| gt[((gt.len() - 1) as f64 * q) as usize];
            let mhz = self.gpu_mhz.iter().filter(|&&f| f > 0.0).sum::<f64>() / self.gpu_mhz.iter().filter(|&&f| f > 0.0).count().max(1) as f64;
            println!("GPU frame ms: median {:.2} | p95 {:.2} | p99 {:.2} | max {:.2} | {:.0} MHz", gp(0.5), gp(0.95), gp(0.99), gp(1.0), mhz);
            println!(
                "frame ms (last 3/4): median {:.2} | p95 {:.2} | p99 {:.2} | max {:.2} | GPU ms {:.2}: {}",
                pct(0.5),
                pct(0.95),
                pct(0.99),
                pct(1.0),
                gpu.gpu_ms[..8].iter().sum::<f64>() / g,
                gpu::PASS_NAMES.iter().zip(gpu.gpu_ms.iter()).map(|(n, t)| format!("{n} {:.2}", t / g)).collect::<Vec<_>>().join(" ")
                    + &format!(" [ap {:.2} c0 {:.2} c1 {:.2} c2 {:.2} c3 {:.2}]", gpu.gpu_ms[8] / g, gpu.gpu_ms[9] / g, gpu.gpu_ms[10] / g, gpu.gpu_ms[11] / g, gpu.gpu_ms[12] / g),
            );
            println!(
                "bench: {} frames in {:.2}s = {:.0} fps | LOD+cull CPU {:.0} µs/frame | last frame: {} tiles, alt {}",
                self.frame,
                secs,
                self.frame as f64 / secs,
                self.lod_us / self.frame as f64,
                lod.stats.drawn,
                fmt_len(self.cam.altitude())
            );
            if std::env::var_os("SHADOW_STATS").is_some() {
                for c in 0..shadow::CASCADES {
                    let tr: u32 = self.tree_buckets.iter().map(|b| b.cascade[c]).sum();
                    let tl: Vec<u32> = (0..4).map(|l| self.tree_buckets.iter().filter(|b| b.lod == l).map(|b| b.cascade[c]).sum()).collect();
                    let ro: u32 = self.rock_buckets.iter().map(|b| b.cascade[c]).sum();
                    println!("cascade {c}: r {:.0} m | tiles {} | trees {tr} by lod {tl:?} | rocks {ro}", cascades.c[c].radius, self.shadow_lists[c].len());
                }
            }
            el.exit();
        }
        // Shadow casters per cascade: every drawn tile (on screen or not) whose bounding
        // sphere reaches the cascade's box.
        for (c, list) in self.shadow_lists.iter_mut().enumerate() {
            list.clear();
            if self.shadows && refresh & (1 << c) != 0 {
                for (i, (_, (center, r), _)) in lod.drawn.iter().enumerate() {
                    if cascades.covers(c, *center - self.cam.local(), *r) {
                        list.push(index[here][i]);
                    }
                }
            }
        }
        let n = gpu.upload(&self.draws, &self.slots, &self.water, (n_coarse, n_screen), &self.shadow_lists);
        // Trees and rocks grow on Earth only (Earth frame = world frame).
        let earth = &self.lods[planets::EARTH];
        gpu.upload_shadows(&cascades.ubo(self.shadows, &haze::CONDITIONS[self.haze]), refresh);
        // Bit mask of the cascades a caster (camera-relative bounding sphere) lands in.
        let casts = |center: DVec3, r: f64| -> u8 {
            (0..shadow::CASCADES).filter(|&c| refresh & (1 << c) != 0 && cascades.covers(c, center, r)).fold(0, |m, c| m | (1 << c))
        };
        if let Some(t) = &mut self.trees {
            let reach = if self.shadows { cascades.reach } else { [-1.0; shadow::CASCADES] };
            let reach = if here == planets::EARTH { reach } else { [-1.0; shadow::CASCADES] };
            t.update(&view, &earth.drawn, earth.sea_level, &reach, casts, &cascades.c.map(|c| 2.0 * c.radius / shadow::MAP_SIZE as f64), &mut self.tree_inst, &mut self.tree_buckets);
            gpu.upload_tree_instances(&self.tree_inst, &self.tree_buckets);
        }
        if let Some(r) = &mut self.rocks {
            let reach = if self.shadows { cascades.reach } else { [-1.0; shadow::CASCADES] };
            let reach = if here == planets::EARTH { reach } else { [-1.0; shadow::CASCADES] };
            r.update(&view, &earth.drawn, earth.sea_level, &reach, casts, &mut self.rock_inst, &mut self.rock_buckets);
            gpu.upload_rock_instances(&self.rock_inst, &self.rock_buckets);
        }

        let target = match &self.target {
            Some(t) => {
                let off = self.lods[t.planet].edits.read().unwrap().get(t.node, 0);
                let dir = planet::node_dir(t.node, None);
                let p = planet::surface_position(t.node, dir, planets::terrain(t.planet).height(dir, 2.0 * VOXEL), off);
                let rel = (planets::center(t.planet) + p - self.cam.pos).as_vec3();
                [rel.x, rel.y, rel.z, (VOXEL * 0.12) as f32]
            }
            None => [0.0; 4],
        };
        let push = Push {
            view_proj: self.cam.view_proj(w as f32 / h as f32).to_cols_array_2d(),
            sun_dir: [
                sun.x,
                sun.y,
                sun.z,
                // w: time (waves, wind), frozen for screenshots (reproducible).
                if self.args.screenshot.is_some() { 10.0 } else { self.start.elapsed().as_secs_f32() },
            ],
            target,
            params: [w as f32, h as f32, 0.0, self.lods[planets::EARTH].sea_level as f32],
            cam_pos: [self.cam.pos.x as f32, self.cam.pos.y as f32, self.cam.pos.z as f32, RADIUS as f32],
        };
        let tan_y = (self.cam.fov_y * 0.5).tan() as f32;
        let (r, u, f) = (self.cam.right().as_vec3(), self.cam.up().as_vec3(), self.cam.fwd().as_vec3());
        let cloud = CloudPush {
            right: [r.x, r.y, r.z, tan_y * w as f32 / h as f32],
            up: [u.x, u.y, u.z, tan_y],
            fwd: [f.x, f.y, f.z, camera::NEAR],
            cam_pos: [push.cam_pos[0], push.cam_pos[1], push.cam_pos[2], push.sun_dir[3]], // w: time (wind)
            sun: [sun.x, sun.y, sun.z, self.args.clouds],
            params: [w as f32, h as f32, RADIUS as f32, self.lods[planets::EARTH].sea_level as f32],
            haze: haze::CONDITIONS[self.haze].ubo(),
            temporal: [0.0; 4],
        };

        // Headless-ish capture mode: wait for streaming to settle, then shoot and quit.
        let mut shot = None;
        if let Some(p) = &self.args.screenshot {
            let trees_ready = self.trees.as_ref().is_none_or(|t| t.stats.missing == 0)
                && self.rocks.as_ref().is_none_or(|r| r.stats.missing == 0);
            let idle = self.lods.iter().all(|l| l.idle());
            self.idle_frames = if idle && trees_ready { self.idle_frames + 1 } else { 0 };
            // (24 frames at least: the clouds' 1-in-16 march has visited every pixel.)
            if (self.idle_frames > 5 && self.frame >= 24) || self.frame >= self.args.max_frames {
                shot = Some(p.clone());
            }
        } else if self.want_shot {
            self.want_shot = false;
            shot = Some(PathBuf::from(format!("shot-{}.ppm", self.frame)));
        }
        let lod = &self.lods[here];
        if let Some(path) = gpu.end_frame(&push, &cloud, n, shot.as_deref()) {
            let s = lod.stats;
            println!(
                "captured {} after {} frames | alt {} | drawn {} | cached {} | finest level {} | trees {}",
                path.display(),
                self.frame,
                fmt_len(self.cam.altitude()),
                s.drawn,
                s.cached,
                s.finest_level,
                self.trees.as_ref().map_or(0, |t| t.stats.trees)
            );
            if self.args.screenshot.is_some() {
                el.exit();
            }
        }

        self.frames_since_title += 1;
        self.title_t += dt;
        if self.title_t > 0.25 {
            let s = lod.stats;
            let edits = lod.edits.read().unwrap().len();
            window.set_title(&format!(
                "{} · {:.0} fps · alt {} · vitesse ×{:.2} · soleil {:02}:{:02} {:+.0}° ×{}{} · tuiles {} affichées / {} en cache / {} en calcul · niveau min {} · arbres {} · rochers {} · coins déplacés {} · mer {:+.0} m · visibilité {} · LOD {:.0}px · {}",
                planets::name(here),
                self.frames_since_title as f64 / self.title_t,
                fmt_len(self.cam.altitude()),
                self.cam.speed_mult,
                self.sun.local_hour(self.cam.local()) as u32,
                (self.sun.local_hour(self.cam.local()).fract() * 60.0) as u32,
                self.sun.elevation(self.cam.local()),
                self.sun.speed,
                if self.sun.paused { " (pause)" } else { "" },
                s.drawn,
                s.cached,
                s.in_flight,
                s.finest_level,
                self.trees.as_ref().map_or(0, |t| t.stats.trees),
                self.rocks.as_ref().map_or(0, |r| r.stats.rocks),
                edits,
                self.lods[planets::EARTH].sea_level,
                haze::CONDITIONS[self.haze].name,
                lod.threshold_px,
                gpu.gpu_name,
            ));
            self.title_t = 0.0;
            self.frames_since_title = 0;
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let window = Arc::new(
            el.create_window(match self.args.size {
                Some((w, h)) => Window::default_attributes().with_title("Planète voxel").with_inner_size(PhysicalSize::new(w, h)),
                None => Window::default_attributes().with_title("Planète voxel").with_inner_size(LogicalSize::new(1600, 900)),
            })
            .unwrap(),
        );
        let t0 = Instant::now();
        let mats = materials::load(&materials::default_dir());
        if mats.loaded.is_empty() {
            eprintln!("materials: none found, using flat colours (run tools/fetch_materials.sh)");
        } else {
            println!("materials: {} loaded in {:.2}s", mats.loaded.join(", "), t0.elapsed().as_secs_f64());
        }
        let t1 = Instant::now();
        let tree_assets = trees::load(&trees::default_dir());
        match &tree_assets {
            Some(a) => println!("trees: {} species loaded in {:.2}s", a.species.len(), t1.elapsed().as_secs_f64()),
            None => eprintln!("trees: none found (run tools/convert_trees.py <pack directory>)"),
        }
        let t2 = Instant::now();
        let rock_assets = rocks::load(&rocks::default_dir());
        match &rock_assets {
            Some(_) => println!("rocks: loaded in {:.2}s", t2.elapsed().as_secs_f64()),
            None => eprintln!("rocks: none found (run tools/convert_rocks.py <pack directory>)"),
        }
        let t3 = Instant::now();
        let cloud_noise = clouds::generate();
        println!("clouds: noise volumes generated in {:.2}s", t3.elapsed().as_secs_f64());
        let gpu = Gpu::new(&window, &mats, tree_assets.as_ref(), rock_assets.as_ref(), &cloud_noise);
        drop(cloud_noise);
        self.rocks = rock_assets.is_some().then(rocks::Rocks::new);
        drop(rock_assets);
        self.trees = tree_assets.as_ref().map(|a| trees::Trees::new(&a.species));
        drop(mats);
        drop(tree_assets);
        println!("GPU: {}", gpu.gpu_name);
        // The vertex arena is split between the planets.
        let per = gpu::ARENA_SLOTS / planets::COUNT as u32;
        let arena = gpu.arena.ptr as *mut mesh::Vertex;
        self.lods = (0..planets::COUNT)
            .map(|p| unsafe { Lod::new(arena, p as u32 * per, per, p as u8, planets::terrain(p)) })
            .collect();
        // Mars has no ocean.
        self.lods[planets::MARS].sea_level = -1e9;
        self.gpu = Some(gpu);
        self.window = Some(window);
        self.last = Instant::now();
        self.bench_start = self.last;
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Resized(_) => {
                if let Some(g) = &mut self.gpu {
                    g.needs_resize = true;
                }
            }
            WindowEvent::Focused(false) => {
                self.keys.clear();
                self.set_grab(false);
            }
            WindowEvent::MouseInput { state: ElementState::Pressed, button: MouseButton::Left, .. } if !self.grabbed => {
                self.set_grab(true);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let y = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y as f64,
                    MouseScrollDelta::PixelDelta(p) => p.y / 40.0,
                };
                self.cam.speed_mult = (self.cam.speed_mult * 1.25f64.powf(y)).clamp(0.01, 100.0);
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let PhysicalKey::Code(code) = event.physical_key else { return };
                if event.state == ElementState::Released {
                    self.keys.remove(&code);
                    return;
                }
                self.keys.insert(code);
                match code {
                    KeyCode::Escape => self.set_grab(false),
                    KeyCode::KeyO if !event.repeat => self.shadows = !self.shadows,
                    KeyCode::KeyV if !event.repeat => self.haze = (self.haze + 1) % haze::CONDITIONS.len(),
                    KeyCode::KeyT if !event.repeat => self.sun.paused = !self.sun.paused,
                    KeyCode::Comma | KeyCode::Period => {
                        let fwd = code == KeyCode::Period;
                        if self.keys.contains(&KeyCode::ShiftLeft) {
                            // Shift: jump one hour.
                            let up = self.cam.local();
                            let h = self.sun.local_hour(up) + if fwd { 1.0 } else { -1.0 };
                            self.sun.set_local_hour(up, h);
                        } else {
                            let f = if fwd { 2.0 } else { 0.5 };
                            self.sun.speed = (self.sun.speed * f).clamp(1.0 / 16.0, 4096.0);
                        }
                    }
                    KeyCode::F12 if !event.repeat => self.want_shot = true,
                    KeyCode::KeyK => self.args.clouds = (self.args.clouds - 0.05).max(-1.0),
                    KeyCode::KeyL => self.args.clouds = (self.args.clouds + 0.05).min(1.0),
                    KeyCode::Digit1 => self.cam.preset(1),
                    KeyCode::Digit2 => self.cam.preset(2),
                    KeyCode::Digit3 => self.cam.preset(3),
                    KeyCode::Digit4 => self.cam.preset(4),
                    KeyCode::Digit5 => self.cam.preset(5),
                    KeyCode::Digit6 => self.cam.preset(6),
                    KeyCode::Digit7 => self.cam.preset(7),
                    KeyCode::Digit8 => self.cam.preset(8),
                    KeyCode::Digit9 => self.cam.preset(9),
                    KeyCode::Digit0 => self.cam.preset(0),
                    KeyCode::F1 => self.cam.preset(11),
                    KeyCode::F2 => self.cam.preset(12),
                    KeyCode::F3 => self.cam.preset(13),
                    KeyCode::F4 => self.cam.preset(14),
                    KeyCode::BracketRight | KeyCode::BracketLeft => {
                        if let Some(l) = self.lods.get_mut(planets::EARTH) {
                            let step = if self.keys.contains(&KeyCode::ShiftLeft) { 100.0 } else { 10.0 };
                            l.sea_level += if code == KeyCode::BracketRight { step } else { -step };
                        }
                    }
                    KeyCode::Equal | KeyCode::NumpadAdd => {
                        for l in &mut self.lods {
                            l.threshold_px = (l.threshold_px / 1.25).max(1.0)
                        }
                    }
                    KeyCode::Minus | KeyCode::NumpadSubtract => {
                        for l in &mut self.lods {
                            l.threshold_px = (l.threshold_px * 1.25).min(64.0)
                        }
                    }
                    KeyCode::Backspace => {
                        if let Some(l) = self.lods.get_mut(self.cam.planet) {
                            l.edits.write().unwrap().clear();
                            l.invalidate_all();
                        }
                    }
                    c => self.edit(c),
                }
            }
            WindowEvent::RedrawRequested => self.redraw(el),
            _ => {}
        }
    }

    fn device_event(&mut self, _el: &ActiveEventLoop, _id: winit::event::DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta } = event {
            if self.grabbed {
                self.cam.look(delta.0 * 0.0022, delta.1 * 0.0022);
            }
        }
    }

    fn about_to_wait(&mut self, _el: &ActiveEventLoop) {
        if let Some(w) = &self.window {
            w.request_redraw();
        }
    }
}

fn main() {
    let args = parse_args();
    let mut cam = Camera::new();
    cam.preset(args.preset);
    cam.look(0.0, -args.pitch.to_radians());
    let mut sun = sun::Sun::new();
    sun.set_local_hour(cam.local(), args.sun_hour);
    let el = EventLoop::new().unwrap();
    el.set_control_flow(ControlFlow::Poll);
    let weather = args.haze;
    let mut app = App {
        args,
        window: None,
        gpu: None,
        lods: Vec::new(),
        parts: Default::default(),
        cam,
        keys: HashSet::new(),
        grabbed: false,
        shadows: std::env::var_os("NO_SHADOWS").is_none(),
        haze: weather,
        sun,
        shadow_lists: Default::default(),
        shadow_cache: Default::default(),
        shadow_planet: usize::MAX,
        last: Instant::now(),
        title_t: 0.0,
        frames_since_title: 0,
        frame: 0,
        idle_frames: 0,
        target: None,
        want_shot: false,
        draws: Vec::with_capacity(gpu::MAX_DRAWS),
        slots: Vec::with_capacity(gpu::MAX_DRAWS),
        water: Vec::with_capacity(gpu::MAX_DRAWS),
        trees: None,
        tree_inst: Vec::with_capacity(trees::MAX_INSTANCES),
        tree_buckets: Vec::new(),
        rocks: None,
        rock_inst: Vec::with_capacity(rocks::MAX_INSTANCES),
        rock_buckets: Vec::new(),
        lod_us: 0.0,
        bench_start: Instant::now(),
        frame_ms: vec![],
        gpu_frame_ms: vec![],
        gpu_mhz: vec![],
        start: Instant::now(),
    };
    el.run_app(&mut app).unwrap();
    // Drop GPU before the window.
    drop(app.trees.take());
    drop(app.rocks.take());
    app.lods.clear();
    drop(app.gpu.take());
}

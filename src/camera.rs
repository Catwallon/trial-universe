//! Planet-aware free camera in f64. "Up" is always the local vertical: the heading frame
//! is parallel-transported along the sphere each frame, pitch is kept separately.

use crate::planet::{RADIUS, VOXEL};
use crate::terrain::terrain;
use glam::{DMat3, DQuat, DVec3, Mat4, Vec4};

pub struct Camera {
    pub pos: DVec3,
    heading: DQuat,
    pitch: f64,
    pub fov_y: f64,
    pub speed_mult: f64,
    /// Relief height under the camera (m), refreshed every update.
    pub ground: f64,
}

/// Above a fully raised corner (+6 cm) and the flat 25 cm facets between corners.
pub const MIN_ALTITUDE: f64 = 0.15;
pub const NEAR: f32 = 0.01;

impl Camera {
    pub fn new() -> Self {
        let mut c = Camera { pos: DVec3::Z * RADIUS * 3.0, heading: DQuat::IDENTITY, pitch: 0.0, fov_y: 65f64.to_radians(), speed_mult: 1.0, ground: 0.0 };
        c.preset(1);
        c
    }

    pub fn preset(&mut self, n: u32) {
        let (dir, alt, pitch, yaw) = match n {
            1 => (DVec3::new(0.35, 0.25, 1.0), RADIUS * 1.6, -89f64, 0.0),
            2 => (find_spot(Spot::Meadow).0, 1.7, -12.0, 0.0),
            3 => (find_spot(Spot::Meadow).0, 0.6, -50.0, 0.0),
            4 => (highest_peak(), 2500.0, -28.0, 0.0),
            6 => {
                let (d, yaw) = find_spot(Spot::Shore);
                (d, 25.0, -14.0, yaw)
            }
            7 => (find_spot(Spot::Desert).0, 1.7, -10.0, 0.0),
            8 => (find_spot(Spot::Rocky).0, 1.7, -20.0, 0.0),
            // Cube corner: three faces meet, shows the lattice seams.
            _ => (DVec3::ONE, 8.0, -70.0, 0.4),
        };
        let dir = dir.normalize();
        let ground = terrain().height(dir, 2.0 * VOXEL);
        self.pos = dir * (RADIUS + ground + alt);
        self.ground = ground;
        let up = dir;
        let east = DVec3::Y.cross(up).try_normalize().unwrap_or(DVec3::X);
        let north = up.cross(east);
        // Heading frame: X = east, Y = up, -Z = north.
        self.heading = DQuat::from_mat3(&DMat3::from_cols(east, up, -north)) * DQuat::from_rotation_y(yaw);
        self.pitch = pitch.to_radians();
    }

    /// Height above the relief.
    pub fn altitude(&self) -> f64 {
        self.pos.length() - RADIUS - self.ground
    }

    fn rot(&self) -> DQuat {
        self.heading * DQuat::from_rotation_x(self.pitch)
    }
    pub fn fwd(&self) -> DVec3 {
        self.rot() * -DVec3::Z
    }
    pub fn right(&self) -> DVec3 {
        self.rot() * DVec3::X
    }
    pub fn up(&self) -> DVec3 {
        self.rot() * DVec3::Y
    }

    pub fn look(&mut self, dx: f64, dy: f64) {
        let up = self.pos.normalize();
        self.heading = (DQuat::from_axis_angle(up, -dx) * self.heading).normalize();
        self.pitch = (self.pitch - dy).clamp(-1.56, 1.56);
    }

    /// `m` = (right, up, forward) input in [-1,1].
    pub fn update(&mut self, m: DVec3, boost: bool, dt: f64) {
        let speed = self.altitude().max(0.01) * 1.2 * self.speed_mult * if boost { 5.0 } else { 1.0 };
        let radial = self.pos.normalize();
        let delta = (self.right() * m.x + radial * m.y + self.fwd() * m.z) * speed * dt;
        self.pos += delta;
        let dir = self.pos.normalize();
        self.ground = terrain().height(dir, 2.0 * VOXEL);
        let r = self.pos.length();
        let floor = RADIUS + self.ground + MIN_ALTITUDE;
        if r < floor {
            self.pos = dir * floor;
        }
        // Parallel transport: keep the heading frame's up on the local vertical.
        let up = self.pos.normalize();
        let cur = self.heading * DVec3::Y;
        self.heading = (DQuat::from_rotation_arc(cur, up) * self.heading).normalize();
    }

    /// Rotation-only view × reversed-Z infinite perspective (Vulkan clip space).
    /// Translation is applied per tile in f64 on the CPU (camera-relative rendering).
    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let (r, u, f) = (self.right().as_vec3(), self.up().as_vec3(), self.fwd().as_vec3());
        let view = Mat4::from_cols(
            Vec4::new(r.x, u.x, -f.x, 0.0),
            Vec4::new(r.y, u.y, -f.y, 0.0),
            Vec4::new(r.z, u.z, -f.z, 0.0),
            Vec4::W,
        );
        let t = 1.0 / (self.fov_y as f32 * 0.5).tan();
        let proj = Mat4::from_cols(
            Vec4::new(t / aspect, 0.0, 0.0, 0.0),
            Vec4::new(0.0, -t, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 0.0, -1.0),
            Vec4::new(0.0, 0.0, NEAR, 0.0),
        );
        proj * view
    }
}

/// Highest point among ~20k directions (relief ≥ 500 m wavelengths), for preset 4.
fn highest_peak() -> DVec3 {
    let t = terrain();
    let n = 20_000;
    (0..n)
        .map(|i| crate::terrain::fib(i, n))
        .map(|d| (t.height(d, 500.0), d))
        .fold((f64::MIN, DVec3::Z), |a, b| if b.0 > a.0 { b } else { a })
        .1
}

#[derive(Clone, Copy, PartialEq)]
enum Spot {
    Meadow,
    Shore,
    Desert,
    Rocky,
}

/// Desert field of the fragment shader (terrain.frag, `aridity`), mirrored in f32.
fn aridity(up: DVec3) -> f32 {
    fn hash13(p: [f32; 3]) -> f32 {
        let f = |x: f32| x - x.floor();
        let mut q = [f(p[0] * 0.1031), f(p[1] * 0.1031), f(p[2] * 0.1031)];
        let d = q[0] * (q[2] + 31.32) + q[1] * (q[1] + 31.32) + q[2] * (q[0] + 31.32);
        q = [q[0] + d, q[1] + d, q[2] + d];
        f((q[0] + q[1]) * q[2])
    }
    fn vnoise(p: [f32; 3]) -> f32 {
        let i = [p[0].floor(), p[1].floor(), p[2].floor()];
        let s = |x: f32| x * x * (3.0 - 2.0 * x);
        let f = [s(p[0] - i[0]), s(p[1] - i[1]), s(p[2] - i[2])];
        let h = |a: f32, b: f32, c: f32| hash13([i[0] + a, i[1] + b, i[2] + c]);
        let l = |a: f32, b: f32, t: f32| a + (b - a) * t;
        l(
            l(l(h(0., 0., 0.), h(1., 0., 0.), f[0]), l(h(0., 1., 0.), h(1., 1., 0.), f[0]), f[1]),
            l(l(h(0., 0., 1.), h(1., 0., 1.), f[0]), l(h(0., 1., 1.), h(1., 1., 1.), f[0]), f[1]),
            f[2],
        )
    }
    let u = up.as_vec3();
    let p = [u.x * 3.0 + 17.0, u.y * 3.0 - 4.0, u.z * 3.0 + 9.0];
    let sc = |k: f32| [p[0] * k, p[1] * k, p[2] * k];
    (0.5 * vnoise(p) + 0.25 * vnoise(sc(2.03)) + 0.125 * vnoise(sc(4.01))) / 0.875
}

/// Local east / north at a direction (same frame as `preset`).
fn local_frame(up: DVec3) -> (DVec3, DVec3) {
    let east = DVec3::Y.cross(up).try_normalize().unwrap_or(DVec3::X);
    (east, up.cross(east))
}

/// A flat-ish place of the requested kind, away from the poles, and a yaw facing the
/// lowest ground around it (the sea, for a shore).
fn find_spot(kind: Spot) -> (DVec3, f64) {
    let t = terrain();
    let n = 20_000;
    let score = |d: DVec3| -> f64 {
        if d.y.abs() > 0.6 {
            return f64::MAX;
        }
        let h = t.height(d, 50.0);
        // Local slope from two nearby samples (~30 m apart).
        let e = d.cross(DVec3::Y).normalize() * (30.0 / RADIUS);
        let slope = ((t.height((d + e).normalize(), 50.0) - h) / 30.0).abs();
        let a = aridity(d) as f64;
        match kind {
            Spot::Meadow if a < 0.5 && h > 40.0 => slope,
            Spot::Desert if a > 0.7 && h > 40.0 => slope,
            // Steepest landform (rock), away from deserts and coasts.
            Spot::Rocky if a < 0.6 && h > 40.0 => -slope,
            Spot::Shore if a < 0.55 && lowest_around(d, 300.0).0 < -5.0 => (h - 3.0).abs() + slope * 100.0,
            _ => f64::MAX,
        }
    };
    let d = (0..n)
        .map(|i| crate::terrain::fib(i, n))
        .map(|d| (score(d), d))
        .fold((f64::MAX, DVec3::Z), |a, b| if b.0 < a.0 { b } else { a })
        .1;
    (d, if kind == Spot::Shore { -lowest_around(d, 300.0).1 } else { 0.0 })
}

/// Lowest relief among 8 points `r` metres around `d`, and its bearing (rad from north).
fn lowest_around(d: DVec3, r: f64) -> (f64, f64) {
    let t = terrain();
    let (east, north) = local_frame(d);
    (0..8)
        .map(|k| k as f64 * std::f64::consts::FRAC_PI_4)
        .map(|a| (t.height((d + (north * a.cos() + east * a.sin()) * (r / RADIUS)).normalize(), 50.0), a))
        .fold((f64::MAX, 0.0), |m, x| if x.0 < m.0 { x } else { m })
}

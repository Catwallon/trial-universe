//! Planet-aware free camera in f64, in the world frame. "Up" is the local vertical of
//! the nearest planet: the heading frame is parallel-transported along the sphere each
//! frame (pitch kept separately). High in space (between the planets) the camera stops
//! re-aligning and turns freely.

use crate::planet::{RADIUS, VOXEL};
use crate::planets::{self, EARTH, MARS};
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
    /// Nearest planet (its relief, vertical and altitude are the camera's).
    pub planet: usize,
}

/// Above a fully raised corner (+6 cm) and the flat 25 cm facets between corners.
pub const MIN_ALTITUDE: f64 = 0.15;
pub const NEAR: f32 = 0.01;

impl Camera {
    pub fn new() -> Self {
        let mut c = Camera { pos: DVec3::Z * RADIUS * 3.0, heading: DQuat::IDENTITY, pitch: 0.0, fov_y: 65f64.to_radians(), speed_mult: 1.0, ground: 0.0, planet: EARTH };
        c.preset(1);
        c
    }

    /// Views 1-9, 0 (10) on Earth; 11-14 (F1-F4): Mars seen from Earth, Mars from orbit, on
    /// Mars' ground facing Earth, a Martian crater / canyon.
    pub fn preset(&mut self, n: u32) {
        let (planet, dir, alt, pitch, yaw) = match n {
            11 => {
                let (d, yaw, pitch) = facing_spot(EARTH, MARS);
                (EARTH, d, 2.0, pitch, yaw)
            }
            12 => (MARS, (-planets::MARS_CENTER).normalize() + DVec3::new(0.3, 0.9, 0.2), RADIUS * 1.2, -89.0, 0.0),
            13 => {
                let (d, yaw, pitch) = facing_spot(MARS, EARTH);
                (MARS, d, 1.7, pitch, yaw)
            }
            14 => (MARS, steepest(MARS), 60.0, -25.0, 0.0),
            _ => {
                let (d, a, p, y) = earth_preset(n);
                (EARTH, d, a, p, y)
            }
        };
        let dir = dir.normalize();
        let ground = planets::terrain(planet).height(dir, 2.0 * VOXEL);
        self.planet = planet;
        self.pos = planets::center(planet) + dir * (RADIUS + ground + alt);
        self.ground = ground;
        let up = dir;
        let east = DVec3::Y.cross(up).try_normalize().unwrap_or(DVec3::X);
        let north = up.cross(east);
        // Heading frame: X = east, Y = up, -Z = north.
        self.heading = DQuat::from_mat3(&DMat3::from_cols(east, up, -north)) * DQuat::from_rotation_y(yaw);
        self.pitch = pitch.to_radians();
    }

    /// Camera position in its planet's frame.
    pub fn local(&self) -> DVec3 {
        self.pos - planets::center(self.planet)
    }

    /// Height above the relief of the nearest planet.
    pub fn altitude(&self) -> f64 {
        self.local().length() - RADIUS - self.ground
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
        // Yaw about the heading frame's own up (the local vertical near a planet).
        let up = self.heading * DVec3::Y;
        self.heading = (DQuat::from_axis_angle(up, -dx) * self.heading).normalize();
        self.pitch = (self.pitch - dy).clamp(-1.56, 1.56);
    }

    /// `m` = (right, up, forward) input in [-1,1].
    pub fn update(&mut self, m: DVec3, boost: bool, dt: f64) {
        let speed = self.altitude().max(0.01) * 1.2 * self.speed_mult * if boost { 5.0 } else { 1.0 };
        let radial = self.heading * DVec3::Y;
        let delta = (self.right() * m.x + radial * m.y + self.fwd() * m.z) * speed * dt;
        self.pos += delta;
        self.planet = planets::nearest(self.pos);
        let local = self.local();
        let dir = local.normalize();
        self.ground = planets::terrain(self.planet).height(dir, 2.0 * VOXEL);
        let r = local.length();
        let floor = RADIUS + self.ground + MIN_ALTITUDE;
        if r < floor {
            self.pos = planets::center(self.planet) + dir * floor;
        }
        // Parallel transport: keep the heading frame's up on the local vertical, fully
        // near the ground, not at all high in space (free flight between the planets).
        let align = 1.0 - smoothstep(25_000.0, 60_000.0, self.altitude());
        if align > 0.0 {
            // Re-level the heading frame but keep looking the same way: the view
            // direction is preserved and its elevation moves into the pitch.
            let f = self.fwd();
            let cur = self.heading * DVec3::Y;
            let up = (DQuat::IDENTITY.slerp(DQuat::from_rotation_arc(cur, dir), align) * cur).normalize();
            let h = (f - up * f.dot(up)).try_normalize().unwrap_or_else(|| {
                let back = self.heading * -DVec3::Z;
                (back - up * back.dot(up)).try_normalize().unwrap_or(up.any_orthonormal_vector())
            });
            self.heading = DQuat::from_mat3(&DMat3::from_cols(up.cross(-h), up, -h)).normalize();
            self.pitch = f.dot(up).clamp(-1.0, 1.0).asin().clamp(-1.56, 1.56);
        }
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

/// Earth views 1-9, 0: (direction, altitude, pitch°, yaw).
fn earth_preset(n: u32) -> (DVec3, f64, f64, f64) {
    match n {
        1 => (DVec3::new(0.35, 0.25, 1.0), RADIUS * 1.6, -89f64, 0.0),
        // Ground views stand in a gap between the city's buildings.
        2 => (city_gap(find_spot(Spot::Meadow).0), 1.7, -12.0, 0.0),
        3 => (city_gap(find_spot(Spot::Meadow).0), 0.6, -50.0, 0.0),
        4 => (highest_peak(), 2500.0, -28.0, 0.0),
        6 => {
            let (d, yaw) = find_spot(Spot::Shore);
            (city_gap(d), 25.0, -14.0, yaw)
        }
        7 => (city_gap(find_spot(Spot::Desert).0), 1.7, -10.0, 0.0),
        // Too steep for buildings: no gap needed.
        8 => (find_spot(Spot::Rocky).0, 1.7, -20.0, 0.0),
        // The city: above its skyline, and down among the towers (at a corner between
        // building cells, which is always clear).
        9 => (city_gap(find_spot(Spot::Meadow).0), 520.0, -9.0, 0.6),
        10 => (city_gap(find_spot(Spot::Meadow).0), 45.0, 9.0, 0.6),
        // Cube corner: three faces meet, shows the lattice seams.
        _ => (DVec3::ONE, 8.0, -70.0, 0.4),
    }
}

/// Nearest corner between building cells of the city (`city.rs`): buildings stand
/// ≥ 62 m from it.
fn city_gap(d: DVec3) -> DVec3 {
    let (face, i, j) = crate::planet::face_coords(d);
    let c = crate::city::CELL as f64;
    crate::city::face_dir(face, (i / c).round() * c, (j / c).round() * c)
}

fn smoothstep(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A spot on planet `on` from which planet `other` stands ~30° above the horizon on
/// the side opposite the (local, afternoon) sun, so its disc is fully lit; plus the
/// yaw and pitch that look at it.
fn facing_spot(on: usize, other: usize) -> (DVec3, f64, f64) {
    let n = 20_000;
    let (mut best, mut out) = (f64::MAX, (DVec3::Z, 0.0, 0.0));
    for i in 0..n {
        let d = crate::terrain::fib(i, n);
        if d.y.abs() > 0.55 {
            continue; // temperate latitudes: no polar cap underfoot
        }
        let p = planets::center(on) + d * RADIUS;
        let to = (planets::center(other) - p).normalize();
        let (east, north) = local_frame(d);
        let elev = to.dot(d).asin();
        let (he, hn) = (to.dot(east), to.dot(north));
        // The sun sits toward +0.6 east / +0.8 north (see main.rs): want the opposite.
        let az_err = (he + 0.6).powi(2) + (hn + 0.8).powi(2) * 1.0;
        let err = (elev - 30f64.to_radians()).powi(2) * 4.0 + az_err * 0.2;
        if err < best {
            best = err;
            let yaw = (-he).atan2(hn);
            out = (d, yaw, elev.to_degrees());
        }
    }
    out
}

/// A ~25° landform slope (crater wall, canyon side) among ~20k directions on planet
/// `p`: steep enough to show the relief, not a texture-stretching cliff.
fn steepest(p: usize) -> DVec3 {
    let t = planets::terrain(p);
    let n = 20_000;
    (0..n)
        .map(|i| crate::terrain::fib(i, n))
        .map(|d| {
            let (east, _) = local_frame(d);
            let h0 = t.height(d, 64.0);
            let h1 = t.height((d + east * (40.0 / RADIUS)).normalize(), 64.0);
            (-(((h1 - h0) / 40.0).abs().atan().to_degrees() - 25.0).abs(), d)
        })
        .fold((f64::MIN, DVec3::Z), |a, b| if b.0 > a.0 { b } else { a })
        .1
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
        let a = crate::fields::aridity(d) as f64;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fly_from_mars_to_earth() {
        let mut c = Camera::new();
        c.preset(12); // Mars orbit
        assert_eq!(c.planet, MARS);
        // Head straight for Earth and fly at the camera's own altitude-scaled speed.
        let to_earth = (planets::center(EARTH) - c.pos).normalize();
        c.heading = DQuat::from_rotation_arc(-DVec3::Z, to_earth);
        c.pitch = 0.0;
        for step in 0..4000 {
            let before = (c.pos, c.heading, c.planet, c.altitude());
            c.update(DVec3::new(0.0, 0.0, 1.0), true, 0.02);
            assert!(c.pos.is_finite() && c.heading.is_finite(), "step {step}: before {before:?}, after {:?} {:?}", c.pos, c.heading);
            if c.planet == EARTH && c.altitude() < 1.0 {
                break;
            }
        }
        assert_eq!(c.planet, EARTH);
        // Never below the ground.
        assert!(c.altitude() >= MIN_ALTITUDE * 0.99, "{}", c.altitude());
    }
}

//! The sun: a directional light that orbits the planet (the planet does not turn).
//!
//! - Not a body in the scene: only a direction, at infinity. Its disc, glare and the
//!   whole lighting (atmosphere, terminator, shadows, night side) follow it.
//! - Circular orbit on a great circle tilted by `TILT` to the equator: the sun climbs
//!   higher on one side of the planet than on the other, and the poles get a short day.
//! - One orbit = one day, `DAY_SECONDS` of real time at speed ×1.
//! - East to west in every sky: it rises in the east and sets in the west.

use glam::DVec3;
use std::f64::consts::TAU;

/// Real seconds per day at speed ×1.
pub const DAY_SECONDS: f64 = 600.0;
/// Orbit tilt to the equator (rad), the Earth's 23.44°.
const TILT: f64 = 0.409;

pub struct Sun {
    /// Angle along the orbit (rad).
    pub phase: f64,
    /// Time multiplier (×1: a day in `DAY_SECONDS`).
    pub speed: f64,
    pub paused: bool,
}

/// Orbit basis: `u` (phase 0), `w` (phase 90°, west of `u`), both normal to the axis.
fn basis() -> (DVec3, DVec3) {
    let axis = DVec3::new(0.0, TILT.cos(), TILT.sin());
    let u = DVec3::X;
    (u, u.cross(axis))
}

impl Sun {
    pub fn new() -> Self {
        Sun { phase: 0.0, speed: 1.0, paused: false }
    }

    /// Unit vector toward the sun, planet frame.
    pub fn dir(&self) -> DVec3 {
        let (u, w) = basis();
        u * self.phase.cos() + w * self.phase.sin()
    }

    pub fn advance(&mut self, dt: f64) {
        if !self.paused {
            self.phase = (self.phase + dt * self.speed * TAU / DAY_SECONDS).rem_euclid(TAU);
        }
    }

    /// Orbit angle of the meridian through `up` (where the sun is at local noon).
    fn noon_phase(up: DVec3) -> f64 {
        let (u, w) = basis();
        up.dot(w).atan2(up.dot(u))
    }

    /// Solar time (hours, 0..24) at the point of the planet above which `up` points.
    pub fn local_hour(&self, up: DVec3) -> f64 {
        ((self.phase - Self::noon_phase(up)) / TAU * 24.0 + 12.0).rem_euclid(24.0)
    }

    /// Sets the solar time at `up` (12 = noon, 6 = sunrise in the east).
    pub fn set_local_hour(&mut self, up: DVec3, hour: f64) {
        self.phase = (Self::noon_phase(up) + (hour - 12.0) / 24.0 * TAU).rem_euclid(TAU);
    }

    /// Elevation above the horizon of `up` (degrees).
    pub fn elevation(&self, up: DVec3) -> f64 {
        self.dir().dot(up.normalize()).clamp(-1.0, 1.0).asin().to_degrees()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rises_east_peaks_at_noon_sets_west() {
        // A point on the equator; east as the camera defines it (Y × up).
        let up = DVec3::new(0.3, 0.0, 1.0).normalize();
        let east = DVec3::Y.cross(up).normalize();
        let mut s = Sun::new();
        s.set_local_hour(up, 12.0);
        assert!((s.local_hour(up) - 12.0).abs() < 1e-9);
        let noon = s.elevation(up);
        assert!(noon > 60.0, "{noon}");
        s.set_local_hour(up, 7.0);
        assert!(s.elevation(up) > 0.0 && s.dir().dot(east) > 0.5);
        s.set_local_hour(up, 17.0);
        assert!(s.elevation(up) > 0.0 && s.dir().dot(east) < -0.5);
        s.set_local_hour(up, 0.0);
        assert!(s.elevation(up) < -60.0);
        // Time runs forward: a quarter day from noon is 18 h.
        s.set_local_hour(up, 12.0);
        s.advance(DAY_SECONDS / 4.0);
        assert!((s.local_hour(up) - 18.0).abs() < 1e-6);
    }
}

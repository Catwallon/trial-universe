//! Sun shadows: cascaded shadow maps fitted to the view, in camera-relative coordinates.
//!
//! - 4 cascades of 2048², split geometrically between the nearest ground and the
//!   shadow range (4 km at ground level, the whole visible disc from orbit).
//! - Each cascade is the bounding sphere of its slice of the view frustum: its size
//!   does not change when the camera turns, and its centre is snapped to the texel
//!   grid (in planet coordinates, f64), so shadow edges do not shimmer.
//! - Cascades are cached (`ShadowCache`): the scene is static, so a cascade is only
//!   rendered again when its slice has moved by 4 % of its radius, the sun has
//!   turned by a tenth of its own penumbra, the view has turned (casters kept for the
//!   old view only), new casters have streamed in, or after half a second. The shaders read each cascade
//!   with the matrix it was rendered with. At most one or two are rendered per frame.
//! - Orthographic, from the sun; the depth range extends `EXTRA` metres toward the sun
//!   so that mountains and trees outside the visible slice still cast into it.
//! - Casters that are not on screen but whose shadow is (a tree behind the camera)
//!   are kept by the culling: see `lod.rs` / `trees.rs` (sweep along the sun).

use glam::{DVec3, Mat4, Vec4};

pub const CASCADES: usize = 4;
pub const MAP_SIZE: u32 = 2048;
/// Casters this far toward the sun from a cascade still land in its depth range (m).
const EXTRA: f64 = 20_000.0;
/// Longest shadow a tree casts that we keep (35 m pine under an 8° sun; the sun
/// orbits, so shadows grow toward dusk).
pub const TREE_SWEEP: f64 = 250.0;
/// Longest shadow the relief casts that we care about (~1.7 km of relief, 8° sun).
pub const TERRAIN_SWEEP: f64 = 12_000.0;

/// std140 uniform block read by the fragment shaders (`shaders/frame.glsl`): the
/// shadow cascades, and the haze of the atmosphere.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ShadowUbo {
    pub light_vp: [[[f32; 4]; 4]; CASCADES],
    /// Metres per texel, per cascade.
    pub texel_world: [f32; 4],
    /// Metres per unit of light-space depth, per cascade.
    pub depth_range: [f32; 4],
    pub right: [f32; 4],
    pub up: [f32; 4],
    /// x: map size, y: fade start (m), z: shadow range (m), w: enabled.
    pub params: [f32; 4],
    /// x: aerosol extinction at sea level (1/m), y: its scale height (m).
    pub haze: [f32; 4],
}

#[derive(Clone, Copy, Default)]
pub struct Cascade {
    /// Centre relative to the camera, radius (m).
    pub center: DVec3,
    pub radius: f64,
    /// Light basis it is rendered with: right, up, forward (= away from the sun).
    pub right: DVec3,
    pub up: DVec3,
    pub fwd: DVec3,
}

pub struct Cascades {
    pub c: [Cascade; CASCADES],
    /// Light basis: right, up, forward (= away from the sun).
    pub right: DVec3,
    pub up: DVec3,
    pub fwd: DVec3,
    /// Shadow range from the camera (m).
    pub far: f64,
    /// Casters farther than this from the camera cannot shadow cascade i (m).
    pub reach: [f64; CASCADES],
}

pub struct ViewParams {
    pub pos: DVec3,
    pub fwd: DVec3,
    pub tan_half_fov_y: f64,
    pub aspect: f64,
    /// Height above the ground (m).
    pub altitude: f64,
}

impl Cascades {
    pub fn new(v: &ViewParams, sun: DVec3) -> Self {
        let near = (v.altitude * 0.6).max(1.0);
        let far = (4000.0 + 3.0 * v.altitude).min(120_000.0).max(near * 8.0);
        let fwd = -sun;
        let r_ref = if v.pos.normalize().dot(fwd).abs() > 0.99 { DVec3::X } else { v.pos.normalize() };
        let right = r_ref.cross(fwd).normalize();
        let up = fwd.cross(right);
        // tan of the half diagonal of the view frustum.
        let k2 = v.tan_half_fov_y * v.tan_half_fov_y * (1.0 + v.aspect * v.aspect);
        let mut c = [Cascade::default(); CASCADES];
        let mut reach = [0.0; CASCADES];
        let mut a = 0.0;
        for i in 0..CASCADES {
            let b = near * (far / near).powf((i + 1) as f64 / CASCADES as f64);
            // Smallest sphere through the slice's near and far corners.
            let z = ((a + b) * 0.5 * (1.0 + k2)).min(b);
            let radius = ((b - z) * (b - z) + b * b * k2).sqrt();
            // Snap the centre to the texel grid, in planet coordinates.
            let texel = 2.0 * radius / MAP_SIZE as f64;
            let abs = v.pos + v.fwd * z;
            let (x, y) = (abs.dot(right), abs.dot(up));
            let snapped = abs + right * ((x / texel).round() * texel - x) + up * ((y / texel).round() * texel - y);
            c[i] = Cascade { center: snapped - v.pos, radius, right, up, fwd };
            reach[i] = c[i].center.length() + radius + TREE_SWEEP;
            a = b;
        }
        Cascades { c, right, up, fwd, far, reach }
    }

    /// Camera-relative position -> light clip space of cascade i (x, y in [-1, 1],
    /// z in [0, 1], 0 nearest to the sun).
    pub fn matrix(&self, i: usize) -> Mat4 {
        let Cascade { center, radius: r, right, up, fwd } = self.c[i];
        let row = |axis: DVec3, scale: f64, add: f64| {
            let a = axis * scale;
            Vec4::new(a.x as f32, a.y as f32, a.z as f32, (add - center.dot(axis) * scale) as f32)
        };
        let depth = 2.0 * r + EXTRA;
        let rows = [
            row(right, 1.0 / r, 0.0),
            row(up, 1.0 / r, 0.0),
            row(fwd, 1.0 / depth, (r + EXTRA) / depth),
            Vec4::new(0.0, 0.0, 0.0, 1.0),
        ];
        Mat4::from_cols(rows[0], rows[1], rows[2], rows[3]).transpose()
    }

    /// Can a caster with this camera-relative bounding sphere land in cascade i?
    pub fn covers(&self, i: usize, center: DVec3, radius: f64) -> bool {
        let Cascade { center: cc, radius: r, right, up, fwd } = self.c[i];
        let v = center - cc;
        let m = r + radius;
        v.dot(right).abs() <= m && v.dot(up).abs() <= m && v.dot(fwd) <= m && v.dot(fwd) >= -(m + EXTRA)
    }

    pub fn ubo(&self, enabled: bool, haze: &crate::haze::Haze) -> ShadowUbo {
        let mut u = ShadowUbo::default();
        for i in 0..CASCADES {
            u.light_vp[i] = self.matrix(i).to_cols_array_2d();
            u.texel_world[i] = (2.0 * self.c[i].radius / MAP_SIZE as f64) as f32;
            u.depth_range[i] = (2.0 * self.c[i].radius + EXTRA) as f32;
        }
        let v4 = |d: DVec3| [d.x as f32, d.y as f32, d.z as f32, 0.0];
        u.right = v4(self.right);
        u.up = v4(self.up);
        u.params = [MAP_SIZE as f32, (self.far * 0.8) as f32, self.far as f32, enabled as u32 as f32];
        u.haze = haze.ubo();
        u
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cascades_cover_the_view_and_map_into_clip_space() {
        let pos = DVec3::new(0.0, 63_710.0, 0.0);
        let fwd = DVec3::new(1.0, -0.2, 0.0).normalize();
        let sun = DVec3::new(0.3, 0.64, 0.7).normalize();
        let v = ViewParams { pos, fwd, tan_half_fov_y: 0.64, aspect: 16.0 / 9.0, altitude: 1.7 };
        let cs = Cascades::new(&v, sun);
        for i in 0..CASCADES {
            let m = cs.matrix(i);
            // The cascade centre maps to the middle of the map.
            let p = m * cs.c[i].center.as_vec3().extend(1.0);
            assert!(p.x.abs() < 1e-3 && p.y.abs() < 1e-3 && p.z > 0.0 && p.z < 1.0, "{i}: {p}");
            // A point toward the sun is nearer (smaller depth).
            let q = m * (cs.c[i].center + sun * cs.c[i].radius * 0.5).as_vec3().extend(1.0);
            assert!(q.z < p.z);
        }
        // Cascades grow with distance and the last one reaches the shadow range.
        assert!(cs.c.windows(2).all(|w| w[0].radius < w[1].radius));
        assert!(cs.c[3].center.length() + cs.c[3].radius >= cs.far * 0.99);
    }
}

/// A cascade as last rendered: where (planet frame), how, and when.
#[derive(Clone, Copy)]
struct Cached {
    c: Cascade,
    /// Absolute centre (planet frame).
    abs: DVec3,
    sun: DVec3,
    view_fwd: DVec3,
    age: u32,
    /// Caster streaming generation when rendered.
    generation: u64,
}

/// Which cascades to render again this frame; the others are read as they are.
#[derive(Default)]
pub struct ShadowCache {
    slots: [Option<Cached>; CASCADES],
}

/// Sun rotation (rad) before a cascade is rendered again: a tenth of the sun's
/// penumbra (a shadow edge moves by occluder distance × angle, its penumbra is
/// occluder distance × 9.3 mrad).
const SUN_TURN: f64 = 0.00093;
/// Slice motion (camera moving or turning) before a cascade is rendered again, in
/// cascade radii: meanwhile the border band of the slice reads the next cascade.
const MOVE: f64 = 0.04;
/// View rotation (cos) before a cascade is rendered again: off-screen casters are
/// only kept where they can shadow the view.
const TURN_COS: f64 = 0.966; // 15°
/// Frames before a cascade is rendered again anyway (streaming, LOD changes).
const MAX_AGE: u32 = 30;

impl ShadowCache {
    pub fn clear(&mut self) {
        self.slots = [None; CASCADES];
    }

    /// The cascades to use this frame (cached ones keep their own matrix) and the bit
    /// mask of those to render now. `pos`: camera (planet frame), `view_fwd`: its axis.
    /// `generation`: changes whenever casters stream in.
    pub fn update(&mut self, ideal: &Cascades, pos: DVec3, view_fwd: DVec3, sun: DVec3, generation: u64) -> (Cascades, u8) {
        // How overdue each cascade is (>= 1: due).
        let mut urgency = [0.0f64; CASCADES];
        for (i, slot) in self.slots.iter_mut().enumerate() {
            let want = ideal.c[i];
            urgency[i] = match slot {
                None => f64::INFINITY,
                Some(k) => {
                    k.age += 1;
                    let moved = (k.abs - (pos + want.center)).length() / (MOVE * want.radius);
                    let grown = (k.c.radius / want.radius - 1.0).abs() / MOVE;
                    let turned = k.sun.dot(sun).clamp(-1.0, 1.0).acos() / SUN_TURN;
                    let looked = if k.view_fwd.dot(view_fwd) < TURN_COS { 1.0 } else { 0.0 };
                    let aged = k.age as f64 / MAX_AGE as f64;
                    let streamed = if k.generation != generation { 1.0 } else { 0.0 };
                    // (+ age: among equally due cascades, the oldest goes first.)
                    moved.max(grown).max(turned).max(looked).max(aged).max(streamed) + k.age as f64 * 1e-3
                }
            };
        }
        // Render the most overdue (missing ones first); a second one only when it is
        // well overdue, so that the cost of a frame stays bounded.
        let mut order: Vec<usize> = (0..CASCADES).filter(|&i| urgency[i] >= 1.0).collect();
        order.sort_by(|&a, &b| urgency[b].total_cmp(&urgency[a]));
        let mut mask = 0u8;
        for (n, &i) in order.iter().enumerate() {
            let missing = self.slots[i].is_none();
            if missing || n == 0 || (n == 1 && urgency[i] >= 2.0) {
                mask |= 1 << i;
                self.slots[i] = Some(Cached { c: ideal.c[i], abs: pos + ideal.c[i].center, sun, view_fwd, age: 0, generation });
            }
        }
        let mut out = Cascades { c: ideal.c, right: ideal.right, up: ideal.up, fwd: ideal.fwd, far: ideal.far, reach: ideal.reach };
        for (i, slot) in self.slots.iter().enumerate() {
            let k = slot.as_ref().unwrap();
            out.c[i] = Cascade { center: k.abs - pos, ..k.c };
            out.reach[i] = out.c[i].center.length() + k.c.radius + TREE_SWEEP;
        }
        (out, mask)
    }
}

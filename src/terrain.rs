//! Procedural relief at real (1:1) scale, per planet: Earth-like (continents,
//! mountains, hills...) or Mars-like (dichotomy, canyons, craters on 11 scales, dunes).
//!
//! The planet is 100× smaller than Earth, but the noise is not: mountains are
//! kilometres high, hills hundreds of metres, rocks decimetres, gravel millimetres.
//! Six layers, 31 octaves of f64 gradient noise, from 2000 km down to 3.75 mm.
//!
//! Engineering points:
//! - f64 everywhere: a 3.75 mm octave sampled 63 km from the centre needs it.
//! - Integer-hashed gradients (no 256-entry permutation table), so nothing repeats:
//!   a table would repeat every 256 wavelengths (≈ 1 m for the gravel octave).
//! - LOD truncation: octaves shorter than 2 quads are dropped (Nyquist), with a fade
//!   to soften transitions. A root tile evaluates ~9 octaves, a voxel tile all 31.
//! - Layers are additive per octave, so a tile can evaluate long-wavelength octaves at
//!   its 4 corners only and interpolate them bilinearly (see `split_wavelength`).

use crate::planet::RADIUS;
use glam::DVec3;
use std::sync::OnceLock;

pub const LAYERS: usize = 6;
pub type Partials = [f64; LAYERS];

/// Which planet's relief.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Earth,
    Mars,
}

/// Octave shape.
#[derive(Clone, Copy, PartialEq)]
enum Shape {
    Perlin,
    Ridged,
    /// Impact craters whose diameter is the octave's wavelength (amplitude = depth).
    Crater,
}

#[derive(Clone, Copy)]
struct LayerDef {
    wavelength: f64, // largest wavelength (m)
    amplitude: f64,  // amplitude of the first octave (m)
    octaves: u32,
    gain: f64,
    shape: Shape,
}

/// Layer index constants (order of `DEFS`).
const CONTINENTS: usize = 0;
const MOUNTAINS: usize = 1;
const HILLS: usize = 2;

const DEFS: [LayerDef; LAYERS] = [
    // Continents / ocean basins: 2000 km → 250 km.
    LayerDef { wavelength: 2_000_000.0, amplitude: 3000.0, octaves: 4, gain: 0.5, shape: Shape::Perlin },
    // Mountain ranges (ridged): 120 km → 7.5 km, Alps/Himalaya-class relief.
    LayerDef { wavelength: 120_000.0, amplitude: 3200.0, octaves: 5, gain: 0.55, shape: Shape::Ridged },
    // Hills: 6 km → 375 m.
    LayerDef { wavelength: 6_000.0, amplitude: 350.0, octaves: 5, gain: 0.5, shape: Shape::Perlin },
    // Terrain detail: 300 m → 9.4 m.
    LayerDef { wavelength: 300.0, amplitude: 25.0, octaves: 6, gain: 0.5, shape: Shape::Perlin },
    // Rocks / ground: 6 m → 4.7 cm.
    LayerDef { wavelength: 6.0, amplitude: 0.45, octaves: 7, gain: 0.5, shape: Shape::Perlin },
    // Gravel: 3 cm → 3.75 mm.
    LayerDef { wavelength: 0.03, amplitude: 0.0025, octaves: 4, gain: 0.55, shape: Shape::Perlin },
];

/// Mars-like relief, same 1:1 scale. Layer meanings differ from Earth's (see combine).
const MARS_DEFS: [LayerDef; LAYERS] = [
    // Hemispheric dichotomy / basins: 2000 km → 250 km.
    LayerDef { wavelength: 2_000_000.0, amplitude: 3500.0, octaves: 4, gain: 0.5, shape: Shape::Perlin },
    // Canyon network (ridged, subtracted): 90 km → 5.6 km.
    LayerDef { wavelength: 90_000.0, amplitude: 2600.0, octaves: 5, gain: 0.55, shape: Shape::Ridged },
    // Impact craters, diameters 20 km → 1.3 m; depth 5 % of the diameter for the big,
    // complex ones, 12 % for small simple bowls (walls ~35° at most).
    LayerDef { wavelength: 20_000.0, amplitude: 1000.0, octaves: 11, gain: 0.0, shape: Shape::Crater },
    // Hills: 5 km → 20 m.
    LayerDef { wavelength: 5_000.0, amplitude: 220.0, octaves: 8, gain: 0.5, shape: Shape::Perlin },
    // Rocky ground: 6 m → 4.7 cm.
    LayerDef { wavelength: 6.0, amplitude: 0.35, octaves: 7, gain: 0.5, shape: Shape::Perlin },
    // Dunes (ridged): 60 m → 15 m, only in low ground (see combine).
    LayerDef { wavelength: 60.0, amplitude: 3.5, octaves: 3, gain: 0.45, shape: Shape::Ridged },
];
/// Crater diameter ratio between successive crater octaves.
const CRATER_STEP: f64 = 0.375;

/// At 1:1 the continental layer (≥ 250 km) barely varies across a 127 km planet: it
/// mostly decides whether the planet is a piece of ocean floor or of a continent.
/// We cut it out of a continent: its mean continental level is shifted to this value.
const CONTINENT_LEVEL: f64 = 600.0;
/// Share of the surface below sea level: the vertical datum is placed so that altitude
/// 0 (sea level) sits at this percentile of the relief.
const OCEAN_FRACTION: f64 = 0.30;
const SEED: u64 = 0x5EED_1A2B_3C4D_5E6F;

struct Octave {
    layer: usize,
    wavelength: f64,
    inv_wl: f64,
    amp: f64,
    shape: Shape,
    seed: u64,
    offset: DVec3,
}

pub struct Terrain {
    pub kind: Kind,
    octaves: Vec<Octave>, // sorted by decreasing wavelength
    bias: f64,
    datum: f64,
    pub h_min: f64,
    pub h_max: f64,
}

#[inline(always)]
fn mix64(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 33;
    h = h.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    h ^ (h >> 33)
}

#[inline(always)]
fn hash3(x: i64, y: i64, z: i64, seed: u64) -> u32 {
    let h = seed
        ^ (x as u64).wrapping_mul(0x9E37_79B1_85EB_CA87)
        ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ (z as u64).wrapping_mul(0x1656_67B1_9E37_79F9);
    (mix64(h) >> 32) as u32
}

#[inline(always)]
fn grad(h: u32, x: f64, y: f64, z: f64) -> f64 {
    match h & 15 {
        0 | 12 => x + y,
        1 | 13 => -x + y,
        2 => x - y,
        3 => -x - y,
        4 => x + z,
        5 => -x + z,
        6 => x - z,
        7 => -x - z,
        8 | 14 => y + z,
        9 => -y + z,
        10 => y - z,
        _ => -y - z,
    }
}

#[inline(always)]
fn fade(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline(always)]
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// 3D gradient noise, roughly in [-1, 1].
#[inline]
pub fn perlin(p: DVec3, seed: u64) -> f64 {
    let f = p.floor();
    let (x0, y0, z0) = (f.x as i64, f.y as i64, f.z as i64);
    let (x, y, z) = (p.x - f.x, p.y - f.y, p.z - f.z);
    let (u, v, w) = (fade(x), fade(y), fade(z));
    let g = |dx: i64, dy: i64, dz: i64| {
        grad(hash3(x0 + dx, y0 + dy, z0 + dz, seed), x - dx as f64, y - dy as f64, z - dz as f64)
    };
    let x00 = lerp(g(0, 0, 0), g(1, 0, 0), u);
    let x10 = lerp(g(0, 1, 0), g(1, 1, 0), u);
    let x01 = lerp(g(0, 0, 1), g(1, 0, 1), u);
    let x11 = lerp(g(0, 1, 1), g(1, 1, 1), u);
    lerp(lerp(x00, x10, v), lerp(x01, x11, v), w)
}

/// Impact craters of diameter `d` around p (planet frame, metres), in units of depth:
/// -1 at the bottom of the bowl, a raised rim (+0.25) and ejecta fading out to 1.6
/// radii. At most one crater per cell of a 3D grid of 3 diameters; crater centres sit
/// in the middle 60 % of their cell, so only the 8 nearest cells can reach p.
fn crater(p: DVec3, d: f64, seed: u64) -> f64 {
    const DENSITY: f64 = 0.45;
    let cs = 3.0 * d;
    let q = p / cs;
    let base = q.floor();
    let f = q - base;
    let o = [if f.x < 0.5 { -1i64 } else { 1 }, if f.y < 0.5 { -1 } else { 1 }, if f.z < 0.5 { -1 } else { 1 }];
    let r_planet = p.length();
    let mut sum = 0.0;
    for k in 0..8i64 {
        let c = [
            base.x as i64 + (k & 1) * o[0],
            base.y as i64 + ((k >> 1) & 1) * o[1],
            base.z as i64 + ((k >> 2) & 1) * o[2],
        ];
        let h = mix64(seed ^ (c[0] as u64).wrapping_mul(0x9E37_79B1_85EB_CA87)
            ^ (c[1] as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ (c[2] as u64).wrapping_mul(0x1656_67B1_9E37_79F9));
        let u = |s: u32| ((h >> s) & 0xFFFF) as f64 / 65535.0;
        if u(0) > DENSITY {
            continue;
        }
        let center = DVec3::new(c[0] as f64 + 0.2 + 0.6 * u(16), c[1] as f64 + 0.2 + 0.6 * u(32), c[2] as f64 + 0.2 + 0.6 * u(48));
        let on_sphere = (center * cs).normalize() * r_planet;
        let rel = 0.6 + 0.6 * ((h >> 8) & 0xFF) as f64 / 255.0; // radius / (d / 2)
        let r = 0.5 * d * rel;
        let x = (p - on_sphere).length() / r;
        if x >= 1.6 {
            continue;
        }
        let prof = if x < 1.0 {
            (x * x - 1.0) + 0.25 * x.powi(4)
        } else {
            let t = ((x - 1.0) / 0.6).clamp(0.0, 1.0);
            0.25 * (1.0 - t * t * (3.0 - 2.0 * t)) / (x * x)
        };
        sum += prof * rel;
    }
    sum
}

#[inline(always)]
fn smoothstep(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Terrain {
    fn new(kind: Kind) -> Self {
        let (defs, seed) = match kind {
            Kind::Earth => (&DEFS, SEED),
            Kind::Mars => (&MARS_DEFS, SEED ^ 0x4D41_5253),
        };
        let mut octaves = Vec::new();
        let mut n = 0u64;
        for (layer, d) in defs.iter().enumerate() {
            let (mut wl, mut amp) = (d.wavelength, d.amplitude);
            for _ in 0..d.octaves {
                n += 1;
                let s = mix64(seed ^ n.wrapping_mul(0x2545_F491_4F6C_DD1D));
                let o = |k: u64| (mix64(s ^ k) >> 11) as f64 / (1u64 << 53) as f64 * 1000.0;
                octaves.push(Octave {
                    layer,
                    wavelength: wl,
                    inv_wl: 1.0 / wl,
                    amp,
                    shape: d.shape,
                    seed: s,
                    offset: DVec3::new(o(1), o(2), o(3)),
                });
                if d.shape == Shape::Crater {
                    wl *= CRATER_STEP;
                    // Big complex craters are shallow, small simple ones deep.
                    amp = wl * if wl > 4000.0 { 0.05 } else { 0.12 };
                } else {
                    wl *= 0.5;
                    amp *= d.gain;
                }
            }
        }
        octaves.sort_by(|a, b| b.wavelength.total_cmp(&a.wavelength));
        let mut t = Terrain { kind, octaves, bias: 0.0, datum: 0.0, h_min: 0.0, h_max: 0.0 };
        let n = 512;
        let mean = (0..n).map(|i| t.partials(fib(i, n), 1e9, 0.0, f64::INFINITY)[CONTINENTS]).sum::<f64>() / n as f64;
        t.bias = match kind {
            Kind::Earth => CONTINENT_LEVEL - mean,
            Kind::Mars => -mean,
        };
        let base = |i: usize| t.partials(fib(i, n), 1e9, 0.0, f64::INFINITY)[CONTINENTS] + t.bias;
        let (lo, hi) = (0..n).map(base).fold((f64::MAX, f64::MIN), |a, c| (a.0.min(c), a.1.max(c)));
        // Datum: altitude 0 at the 30th percentile of the relief (sea level on Earth).
        let m = 4096;
        let mut hs: Vec<f64> = (0..m).map(|i| t.height(fib(i, m), 50.0)).collect();
        hs.sort_by(f64::total_cmp);
        t.datum = hs[(OCEAN_FRACTION * m as f64) as usize];
        // Bounds: large-scale extremes over the planet (+ margin) plus every other layer.
        let sum = |l: usize| t.octaves.iter().filter(|o| o.layer == l).map(|o| o.amp * t.shape_amp(o.shape)).sum::<f64>();
        let rest: f64 = (MOUNTAINS..LAYERS).map(sum).sum();
        t.h_max = hi + 200.0 + rest - t.datum;
        t.h_min = lo - 200.0 - rest - t.datum;
        t
    }

    /// Peak value of one octave shape, in units of its amplitude.
    fn shape_amp(&self, s: Shape) -> f64 {
        if s == Shape::Crater { 1.25 * 1.2 } else { 1.0 }
    }

    /// Per-layer sums of the octaves with wavelength in [lo, hi), skipping those
    /// shorter than `min_wl` (fade between min_wl and 2·min_wl).
    #[inline]
    pub fn partials(&self, dir: DVec3, min_wl: f64, lo: f64, hi: f64) -> Partials {
        let p = dir * RADIUS;
        let mut out = [0.0; LAYERS];
        for o in &self.octaves {
            if o.wavelength >= hi {
                continue;
            }
            if o.wavelength < lo || o.wavelength < min_wl {
                break; // sorted: everything after is shorter
            }
            let w = smoothstep(min_wl, 2.0 * min_wl, o.wavelength);
            let v = match o.shape {
                Shape::Perlin => perlin(p * o.inv_wl + o.offset, o.seed),
                Shape::Ridged => {
                    let r = 1.0 - perlin(p * o.inv_wl + o.offset, o.seed).abs();
                    r * r
                }
                Shape::Crater => crater(p, o.wavelength, o.seed),
            };
            out[o.layer] += v * o.amp * w;
        }
        out
    }

    /// Layers → height (m).
    #[inline]
    pub fn combine(&self, p: &Partials) -> f64 {
        match self.kind {
            Kind::Earth => {
                // Mountains and hills are stronger on land.
                let cont = p[CONTINENTS] + self.bias;
                let land = smoothstep(-200.0, 800.0, cont);
                cont + p[MOUNTAINS] * (0.35 + 0.65 * land) + p[HILLS] * (0.5 + 0.5 * land) + p[3] + p[4] + p[5] - self.datum
            }
            Kind::Mars => {
                // Canyons cut into the plains; dunes gather in low ground and crater floors.
                let base = p[0] + self.bias - 0.6 * p[1];
                let low = smoothstep(-200.0, -1500.0, base).max(smoothstep(-5.0, -60.0, p[2]));
                base + p[2] + p[3] + p[4] + p[5] * low - self.datum
            }
        }
    }

    /// Height above the reference sphere (m) with every octave ≥ `min_wl`.
    pub fn height(&self, dir: DVec3, min_wl: f64) -> f64 {
        self.combine(&self.partials(dir, min_wl, 0.0, f64::INFINITY))
    }

    /// Upper bound of the relief carried by octaves shorter than `wl`.
    pub fn amplitude_below(&self, wl: f64) -> f64 {
        self.octaves.iter().filter(|o| o.wavelength < wl).map(|o| o.amp * self.shape_amp(o.shape)).sum()
    }

    /// Shortest wavelength whose octaves (and all longer ones) can be interpolated
    /// bilinearly across a tile of `span` metres with < 10 µm error.
    pub fn split_wavelength(&self, span: f64) -> f64 {
        let mut err = 0.0;
        let mut split = f64::INFINITY;
        for o in &self.octaves {
            // A crater rim is much sharper than a sinusoid of its diameter.
            let sharp = if o.shape == Shape::Crater { 6.0 } else { 1.0 };
            let k = std::f64::consts::PI * span * o.inv_wl * sharp;
            err += o.amp * self.shape_amp(o.shape) * k * k * 0.5;
            if err > 1e-5 {
                break;
            }
            split = o.wavelength;
        }
        split
    }
}

/// Fibonacci-sphere direction i of n.
pub fn fib(i: usize, n: usize) -> DVec3 {
    let z = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
    let a = i as f64 * 2.399_963_229_728_653;
    let r = (1.0 - z * z).sqrt();
    DVec3::new(r * a.cos(), r * a.sin(), z)
}

/// Earth's relief (the home planet).
pub fn terrain() -> &'static Terrain {
    terrain_of(Kind::Earth)
}

pub fn terrain_of(kind: Kind) -> &'static Terrain {
    static EARTH: OnceLock<Terrain> = OnceLock::new();
    static MARS: OnceLock<Terrain> = OnceLock::new();
    match kind {
        Kind::Earth => EARTH.get_or_init(|| Terrain::new(Kind::Earth)),
        Kind::Mars => MARS.get_or_init(|| Terrain::new(Kind::Mars)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_and_bounded() {
        let t = terrain();
        let mut lo = f64::MAX;
        let mut hi = f64::MIN;
        for i in 0..2000 {
            let d = fib(i, 2000);
            let h = t.height(d, 0.005);
            assert_eq!(h, t.height(d, 0.005));
            assert!(h >= t.h_min && h <= t.h_max);
            lo = lo.min(h);
            hi = hi.max(h);
        }
        // Real-scale relief: kilometres of range.
        assert!(hi - lo > 1000.0, "range {lo}..{hi}");
    }

    #[test]
    fn split_is_additive() {
        let t = terrain();
        let d = DVec3::new(0.3, -0.5, 0.8).normalize();
        let s = t.split_wavelength(0.08);
        let a = t.partials(d, 0.005, 0.0, s);
        let b = t.partials(d, 0.005, s, f64::INFINITY);
        let full = t.partials(d, 0.005, 0.0, f64::INFINITY);
        for l in 0..LAYERS {
            assert!((a[l] + b[l] - full[l]).abs() < 1e-9);
        }
        // An 8 cm voxel tile can interpolate everything from ~hundreds of metres up.
        assert!(s > 100.0 && s.is_finite(), "split {s}");
    }

    #[test]
    fn fine_octaves_are_millimetric() {
        // Moving 1 voxel changes the height by about a millimetre, not metres.
        let t = terrain();
        let d0 = DVec3::new(0.2, 0.7, 0.4).normalize();
        let d1 = (d0 * RADIUS + DVec3::new(0.0025, 0.0, 0.0)).normalize();
        let dh = (t.height(d0, 0.005) - t.height(d1, 0.005)).abs();
        assert!(dh < 0.02, "dh = {dh}");
    }

    #[test]
    fn mars_has_craters_and_relief() {
        let t = terrain_of(Kind::Mars);
        let (mut lo, mut hi) = (f64::MAX, f64::MIN);
        for i in 0..2000 {
            let h = t.height(fib(i, 2000), 50.0);
            assert!(h >= t.h_min && h <= t.h_max, "{h} not in {}..{}", t.h_min, t.h_max);
            lo = lo.min(h);
            hi = hi.max(h);
        }
        assert!(hi - lo > 1000.0, "range {lo}..{hi}");
        // Somewhere a crater bowl: walking across a few km finds a dip of tens of metres.
        let d = fib(77, 2000);
        let e = d.cross(DVec3::Y).normalize();
        let prof: Vec<f64> = (0..400).map(|k| t.height((d + e * (k as f64 * 25.0 / RADIUS)).normalize(), 50.0)).collect();
        let span = prof.iter().cloned().fold(f64::MIN, f64::max) - prof.iter().cloned().fold(f64::MAX, f64::min);
        assert!(span > 20.0, "flat transect: {span} m");
    }

    #[test]
    fn mars_split_is_additive() {
        let t = terrain_of(Kind::Mars);
        let d = DVec3::new(-0.4, 0.2, 0.7).normalize();
        let s = t.split_wavelength(8.0);
        let a = t.partials(d, 0.5, 0.0, s);
        let b = t.partials(d, 0.5, s, f64::INFINITY);
        let full = t.partials(d, 0.5, 0.0, f64::INFINITY);
        for l in 0..LAYERS {
            assert!((a[l] + b[l] - full[l]).abs() < 1e-9);
        }
    }

    #[test]
    #[ignore]
    fn print_height_percentiles() {
        let t = terrain();
        let mut h: Vec<f64> = (0..20_000).map(|i| t.height(fib(i, 20_000), 50.0)).collect();
        h.sort_by(f64::total_cmp);
        for p in [0, 5, 10, 20, 30, 40, 50, 70, 90, 100] {
            println!("p{p}: {:.0} m", h[(p * (h.len() - 1)) / 100]);
        }
    }

    #[test]
    #[ignore]
    fn print_slope_percentiles() {
        let t = terrain();
        for base in [0.05f64, 1.0, 30.0, 300.0] {
            let mut sl: Vec<f64> = (0..4000)
                .map(|i| {
                    let d = fib(i, 4000);
                    let e = d.cross(DVec3::Y).normalize() * (base / RADIUS);
                    let f = d.cross(e).normalize() * (base / RADIUS);
                    let h = t.height(d, 0.005);
                    let gx = (t.height((d + e).normalize(), 0.005) - h) / base;
                    let gy = (t.height((d + f).normalize(), 0.005) - h) / base;
                    (gx * gx + gy * gy).sqrt().atan().to_degrees()
                })
                .collect();
            sl.sort_by(f64::total_cmp);
            let p = |q: usize| sl[q * (sl.len() - 1) / 100];
            println!("base {base:>6} m: p50 {:.1}°  p80 {:.1}°  p90 {:.1}°  p95 {:.1}°  p99 {:.1}°", p(50), p(80), p(90), p(95), p(99));
        }
    }
}

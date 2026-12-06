//! Tileable 3D noise volumes for the volumetric clouds (generated on the CPU at start-up,
//! a fraction of a second on all cores).
//!
//! - **shape** (128³ RGBA8): R = Perlin-Worley (billowy, connected), G/B/A = Worley fBm at
//!   increasing frequencies. Builds the large cloud forms.
//! - **detail** (64³ RGBA8): Worley fBm at 3 frequencies. Erodes the edges (wisps at the
//!   bottom, cauliflower billows at the top).
//! - **weather** (64³ RGBA8, very low frequency): R = coverage, G = cloud type (0 stratus
//!   → 1 cumulus congestus), B = precipitation-ish darkening. Sampled in 3D on the sphere
//!   (no 2D map to wrap around the planet).
//!
//! All channels tile exactly on the volume's period (lattice hashed modulo the period).

pub const SHAPE: usize = 128;
pub const DETAIL: usize = 64;
pub const WEATHER: usize = 64;

pub struct CloudNoise {
    pub shape: Vec<u8>,
    pub detail: Vec<u8>,
    pub weather: Vec<u8>,
}

fn hash(x: i32, y: i32, z: i32, seed: u32) -> u32 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343) ^ (y as u32).wrapping_mul(0xd816_3841) ^ (z as u32).wrapping_mul(0xcb1a_b31f);
    h ^= seed.wrapping_mul(0x9e37_79b9);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^ (h >> 16)
}
fn h01(h: u32) -> f32 {
    (h >> 8) as f32 / (1u32 << 24) as f32
}

/// Periodic gradient noise in about [-1, 1]; `p` in lattice units, period `per` cells.
fn perlin(p: [f32; 3], per: i32, seed: u32) -> f32 {
    let i = p.map(|v| v.floor() as i32);
    let f = [p[0] - i[0] as f32, p[1] - i[1] as f32, p[2] - i[2] as f32];
    let s = f.map(|t| t * t * t * (t * (t * 6.0 - 15.0) + 10.0));
    let grad = |dx: i32, dy: i32, dz: i32| -> f32 {
        let h = hash((i[0] + dx).rem_euclid(per), (i[1] + dy).rem_euclid(per), (i[2] + dz).rem_euclid(per), seed);
        // 12 edge directions of the cube.
        let (x, y, z) = (f[0] - dx as f32, f[1] - dy as f32, f[2] - dz as f32);
        match h % 12 {
            0 => x + y,
            1 => -x + y,
            2 => x - y,
            3 => -x - y,
            4 => x + z,
            5 => -x + z,
            6 => x - z,
            7 => -x - z,
            8 => y + z,
            9 => -y + z,
            10 => y - z,
            _ => -y - z,
        }
    };
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let x00 = lerp(grad(0, 0, 0), grad(1, 0, 0), s[0]);
    let x10 = lerp(grad(0, 1, 0), grad(1, 1, 0), s[0]);
    let x01 = lerp(grad(0, 0, 1), grad(1, 0, 1), s[0]);
    let x11 = lerp(grad(0, 1, 1), grad(1, 1, 1), s[0]);
    lerp(lerp(x00, x10, s[1]), lerp(x01, x11, s[1]), s[2])
}

/// Periodic inverted Worley (1 - F1, in [0, 1]); `p` in cell units, period `per` cells.
fn worley(p: [f32; 3], per: i32, seed: u32) -> f32 {
    let i = p.map(|v| v.floor() as i32);
    let mut best = 9.0f32;
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let c = [i[0] + dx, i[1] + dy, i[2] + dz];
                let h = hash(c[0].rem_euclid(per), c[1].rem_euclid(per), c[2].rem_euclid(per), seed);
                let fp = [
                    c[0] as f32 + h01(h),
                    c[1] as f32 + h01(hash(h as i32, 1, 0, seed)),
                    c[2] as f32 + h01(hash(h as i32, 2, 0, seed)),
                ];
                let d = (fp[0] - p[0]).powi(2) + (fp[1] - p[1]).powi(2) + (fp[2] - p[2]).powi(2);
                best = best.min(d);
            }
        }
    }
    1.0 - best.sqrt().min(1.0)
}

/// 3-octave Worley fBm with base frequency `freq` (cells per period of the volume).
fn worley_fbm(u: [f32; 3], freq: i32, seed: u32) -> f32 {
    let w = |f: i32, s: u32| worley(u.map(|v| v * f as f32), f, seed.wrapping_add(s));
    w(freq, 0) * 0.625 + w(freq * 2, 1) * 0.25 + w(freq * 4, 2) * 0.125
}

fn perlin_fbm(u: [f32; 3], freq: i32, octaves: u32, seed: u32) -> f32 {
    let (mut sum, mut amp, mut norm, mut f) = (0.0, 1.0, 0.0, freq);
    for o in 0..octaves {
        sum += perlin(u.map(|v| v * f as f32), f, seed.wrapping_add(o)) * amp;
        norm += amp;
        amp *= 0.5;
        f *= 2;
    }
    sum / norm
}

fn remap(x: f32, lo: f32, hi: f32, nlo: f32, nhi: f32) -> f32 {
    nlo + (x - lo) / (hi - lo) * (nhi - nlo)
}

/// Fill a `n³` RGBA8 volume, z-slices spread over all cores.
fn volume(n: usize, texel: impl Fn([f32; 3]) -> [f32; 4] + Sync) -> Vec<u8> {
    let mut out = vec![0u8; n * n * n * 4];
    let threads = std::thread::available_parallelism().map_or(4, |t| t.get());
    let rows = (n + threads - 1) / threads;
    std::thread::scope(|s| {
        for (ci, chunk) in out.chunks_mut(rows * n * n * 4).enumerate() {
            let texel = &texel;
            s.spawn(move || {
                for (k, px) in chunk.chunks_exact_mut(4).enumerate() {
                    let idx = ci * rows * n * n + k;
                    let (x, y, z) = (idx % n, (idx / n) % n, idx / (n * n));
                    let u = [(x as f32 + 0.5) / n as f32, (y as f32 + 0.5) / n as f32, (z as f32 + 0.5) / n as f32];
                    let v = texel(u);
                    for c in 0..4 {
                        px[c] = (v[c].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    }
                }
            });
        }
    });
    out
}

pub fn generate() -> CloudNoise {
    let shape = volume(SHAPE, |u| {
        // Perlin-Worley: Perlin fBm whose low values are pushed up by billowy Worley.
        let p = perlin_fbm(u, 4, 4, 11) * 0.5 + 0.5;
        let p = p.clamp(0.0, 1.0).powf(1.15);
        let w = worley_fbm(u, 4, 21);
        let pw = remap(p, 0.0, 1.0, w, 1.0);
        [pw, worley_fbm(u, 4, 31), worley_fbm(u, 8, 41), worley_fbm(u, 16, 51)]
    });
    let detail = volume(DETAIL, |u| [worley_fbm(u, 3, 61), worley_fbm(u, 6, 71), worley_fbm(u, 12, 81), 1.0]);
    let weather = volume(WEATHER, |u| {
        let cov = perlin_fbm(u, 3, 4, 91) * 0.5 + 0.5;
        let clusters = worley_fbm(u, 4, 101);
        let ty = perlin_fbm(u, 2, 3, 111) * 0.5 + 0.5;
        let rain = perlin_fbm(u, 5, 2, 121) * 0.5 + 0.5;
        [(cov * 0.65 + clusters * 0.45 - 0.1).clamp(0.0, 1.0), remap(ty, 0.3, 0.7, 0.0, 1.0), rain, 1.0]
    });
    CloudNoise { shape, detail, weather }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noise_tiles_and_spans_range() {
        // Periodicity: the value at u and u + 1 (one period) must agree.
        for i in 0..50 {
            let u = [i as f32 * 0.137 % 1.0, i as f32 * 0.311 % 1.0, i as f32 * 0.071 % 1.0];
            let v = u.map(|x| x + 1.0);
            assert!((worley_fbm(u, 4, 3) - worley_fbm(v, 4, 3)).abs() < 1e-3);
            assert!((perlin_fbm(u, 4, 3, 3) - perlin_fbm(v, 4, 3, 3)).abs() < 1e-3);
        }
        let n = generate();
        let r: Vec<u8> = n.shape.chunks_exact(4).map(|p| p[0]).collect();
        let (lo, hi) = (*r.iter().min().unwrap(), *r.iter().max().unwrap());
        assert!(lo < 128 && hi > 200, "Perlin-Worley range {lo}..{hi}");
    }
}

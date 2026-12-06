//! Low-frequency fields shared with the shaders (shaders/common.glsl), mirrored in f32
//! with the same arithmetic so the CPU (placement, presets) and the GPU (shading) agree.

use glam::DVec3;

fn fract(x: f32) -> f32 {
    x - x.floor()
}

fn hash13(p: [f32; 3]) -> f32 {
    let mut q = [fract(p[0] * 0.1031), fract(p[1] * 0.1031), fract(p[2] * 0.1031)];
    let d = q[0] * (q[2] + 31.32) + q[1] * (q[1] + 31.32) + q[2] * (q[0] + 31.32);
    q = [q[0] + d, q[1] + d, q[2] + d];
    fract((q[0] + q[1]) * q[2])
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

fn fbm(p: [f32; 3], octaves: &[(f32, f32)]) -> f32 {
    let mut sum = 0.0;
    let mut norm = 0.0;
    for &(k, w) in octaves {
        sum += w * vnoise([p[0] * k, p[1] * k, p[2] * k]);
        norm += w;
    }
    sum / norm
}

/// Desert zones (features of ~20 km). GLSL: `aridity`.
pub fn aridity(up: DVec3) -> f32 {
    let u = up.as_vec3();
    fbm([u.x * 3.0 + 17.0, u.y * 3.0 - 4.0, u.z * 3.0 + 9.0], &[(1.0, 0.5), (2.03, 0.25), (4.01, 0.125)])
}

/// Forest density in [0, 1]: patches of a few km with ~1 km detail on their edges,
/// 0 outside forests. GLSL: `forest`.
pub fn forest(up: DVec3) -> f32 {
    let u = up.as_vec3();
    let f = fbm(
        [u.x * 12.0 + 3.1, u.y * 12.0 + 7.7, u.z * 12.0 - 2.3],
        &[(1.0, 0.5), (2.03, 0.25), (4.01, 0.125), (8.05, 0.0625)],
    );
    let t = ((f - 0.52) / 0.10).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Rock clustering in [0, 1]: boulder fields of ~100 m with ~40 m detail (CPU only).
pub fn rock_clusters(up: DVec3) -> f32 {
    let u = up.as_vec3();
    fbm([u.x * 600.0 + 5.3, u.y * 600.0 - 1.9, u.z * 600.0 + 8.1], &[(1.0, 0.65), (2.5, 0.35)])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forest_covers_part_of_the_planet() {
        let n = 20_000;
        let covered = (0..n).filter(|&i| forest(crate::terrain::fib(i, n)) > 0.0).count() as f64 / n as f64;
        assert!((0.1..0.7).contains(&covered), "forest coverage {covered}");
    }
}

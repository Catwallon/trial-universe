//! Haze: the aerosols of the boundary layer (dust, sea salt, water droplets), which
//! set how far one sees. Pure air (Rayleigh) alone would show a ridge 200 km away;
//! on Earth, the meteorological visibility is usually 10–40 km, and distant relief
//! fades into the colour of the horizon well before that.
//!
//! The haze is the Mie component of the atmosphere (`shaders/atmosphere.glsl`):
//! its sea-level extinction comes from the visibility (Koschmieder: contrast 2 %,
//! V = 3.912 / β) and it thins out exponentially with altitude, so peaks rise out of
//! it. Mist is a thin, dense layer that fills the valleys.
//!
//! Tiles that the haze hides completely are not drawn (see `lod.rs`).

/// Weather conditions cycled with V.
#[derive(Clone, Copy)]
pub struct Haze {
    pub name: &'static str,
    /// Meteorological visibility at sea level (m).
    pub visibility: f64,
    /// Scale height of the aerosols (m).
    pub height: f64,
}

pub const CONDITIONS: [Haze; 4] = [
    Haze { name: "normale (30 km)", visibility: 30_000.0, height: 1200.0 },
    Haze { name: "brumeuse (10 km)", visibility: 10_000.0, height: 1000.0 },
    Haze { name: "brume (2,5 km)", visibility: 2_500.0, height: 250.0 },
    Haze { name: "très claire (80 km)", visibility: 80_000.0, height: 1500.0 },
];

/// Rayleigh extinction at 550 nm (the eye's reference for the visibility), sea level.
const BETA_R_GREEN: f64 = 13.558e-6;
/// Least extinguished channel of the clear air (red: Rayleigh + ozone), sea level.
const BETA_R_MIN: f64 = 7.021e-6;
const H_R: f64 = 8000.0;
/// Below exp(-6.9) ≈ 0.1 % of transmittance, a surface is indistinguishable from the
/// haze in front of it.
const HIDDEN_DEPTH: f64 = 6.9;

impl Haze {
    /// Aerosol extinction at sea level (1/m): what the air must add to the Rayleigh
    /// extinction for the given visibility.
    pub fn extinction(&self) -> f64 {
        (3.912 / self.visibility - BETA_R_GREEN).max(1e-7)
    }

    /// Read by the shaders: x = aerosol extinction (1/m), y = scale height (m).
    pub fn ubo(&self) -> [f32; 4] {
        [self.extinction() as f32, self.height as f32, 0.0, 0.0]
    }

    /// Is everything farther than `dist` (m) hidden, along any straight path whose
    /// highest point is at altitude `h_max` (m above sea level)? Along the path the
    /// air is at least as dense as at `h_max` (the distance to the planet centre is
    /// convex along a segment), which bounds its optical depth from below.
    pub fn hides(&self, dist: f64, h_max: f64) -> bool {
        let beta = self.extinction() * (-h_max / self.height).exp() + BETA_R_MIN * (-h_max / H_R).exp();
        dist * beta > HIDDEN_DEPTH
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visibility_matches_koschmieder() {
        for h in CONDITIONS {
            // 2 % contrast left at the visibility distance, at sea level (green).
            let t = (-(h.extinction() + BETA_R_GREEN) * h.visibility).exp();
            assert!((t - 0.02).abs() < 1e-3, "{}: {t}", h.name);
        }
    }

    #[test]
    fn hidden_only_far_and_low() {
        let mist = CONDITIONS[2];
        assert!(!mist.hides(2_500.0, 0.0));
        assert!(mist.hides(20_000.0, 0.0));
        // Above the mist layer, the view clears.
        assert!(!mist.hides(20_000.0, 2_000.0));
    }
}

//! The planetary system: the home planet (Earth-like) at the origin and a Mars-like
//! neighbour close enough to fill a good part of the sky.
//!
//! Both have the same radius, so the 25 cm voxel lattice, the LOD and the mesher are
//! shared; each has its own relief, materials and atmosphere. Every planet-local
//! module works in the planet's own frame (centre at the origin); positions are moved
//! between frames by subtracting the planet's centre (no rotation).
//! Mirrored in shaders/common.glsl (MARS_CENTER).

use crate::haze::Haze;
use crate::terrain::{self, Kind, Terrain};
use glam::DVec3;

pub const EARTH: usize = 0;
pub const MARS: usize = 1;
pub const COUNT: usize = 2;

/// Mars' centre in the world (= Earth) frame: 330 km away, so the two atmospheres
/// (80 + 60 km thick) stay apart. Seen from Earth's facing side Mars spans ~28°.
pub const MARS_CENTER: DVec3 = DVec3::new(210_530.0, 92_105.0, -236_850.0);

pub fn center(p: usize) -> DVec3 {
    if p == MARS { MARS_CENTER } else { DVec3::ZERO }
}

pub fn kind(p: usize) -> Kind {
    if p == MARS { Kind::Mars } else { Kind::Earth }
}

pub fn terrain(p: usize) -> &'static Terrain {
    terrain::terrain_of(kind(p))
}

pub fn name(p: usize) -> &'static str {
    if p == MARS { "Mars" } else { "Terre" }
}

/// Planet whose surface is closest to the world position `pos`.
/// Haze that limits how far one sees on planet `p` (tile culling, `lod.rs`): Earth's
/// comes from the weather; Mars' dust is fixed (atmosphere.glsl: ~4.6e-5 /m of least
/// extinction, 6 km scale height), so its far relief stays visible beyond Earth's.
pub fn haze(p: usize, earth: Haze) -> Haze {
    match kind(p) {
        Kind::Earth => earth,
        Kind::Mars => Haze { name: "Mars", visibility: 70_000.0, height: 6000.0 },
    }
}

pub fn nearest(pos: DVec3) -> usize {
    (0..COUNT).min_by(|&a, &b| (pos - center(a)).length().total_cmp(&(pos - center(b)).length())).unwrap()
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::planet::RADIUS;

    #[test]
    fn atmospheres_do_not_overlap() {
        let d = MARS_CENTER.length();
        assert!((d - 330_000.0).abs() < 500.0, "{d}");
        assert!(d > 2.0 * RADIUS + 80_000.0 + 60_000.0);
        assert_eq!(nearest(DVec3::ZERO), EARTH);
        assert_eq!(nearest(MARS_CENTER * 0.9), MARS);
    }
}

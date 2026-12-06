//! PBR terrain materials (CC0, ambientCG, 2K), fetched by `tools/fetch_materials.sh`.
//!
//! Each material becomes one layer of three texture arrays:
//! - albedo  RGBA8 sRGB  (colour)
//! - normal  RGBA8 UNORM (OpenGL-convention tangent-space normal)
//! - orh     RGBA8 UNORM (R = ambient occlusion, G = roughness, B = height)
//! Layer index = material id, as used by the fragment shader (blended per pixel).

use std::path::{Path, PathBuf};

/// (slot directory, ambientCG asset id, fallback colour) — order = texture layer.
/// Layers 0-3: Earth (grass, sand, rock, snow); 4-7: Mars (regolith, dust, rock, ice:
/// the snow textures again, tinted in the shader).
pub const SLOTS: [(&str, &str, [u8; 3]); 8] = [
    ("grass", "Grass004", [62, 88, 38]),
    ("sand", "Ground080", [196, 176, 136]),
    ("rock", "Rock058", [104, 102, 100]),
    ("snow", "Snow010A", [232, 236, 242]),
    ("mars_regolith", "Ground108", [150, 88, 58]),
    ("mars_dust", "Ground097", [190, 120, 78]),
    ("mars_rock", "Rock029", [128, 70, 48]),
    ("snow", "Snow010A", [236, 226, 220]),
];

pub struct Materials {
    pub size: u32,
    pub layers: u32,
    pub albedo: Vec<u8>,
    pub normal: Vec<u8>,
    pub orh: Vec<u8>,
    pub loaded: Vec<&'static str>,
}

struct Layer {
    albedo: Vec<u8>,
    normal: Vec<u8>,
    orh: Vec<u8>,
}

pub fn default_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/materials")
}

fn load_layer(dir: &Path, slot: &str, id: &str, size: u32) -> Option<Layer> {
    let file = |map: &str| dir.join(slot).join(format!("{id}_2K-JPG_{map}.jpg"));
    let fit = |img: image::DynamicImage| {
        if img.width() == size && img.height() == size {
            img
        } else {
            img.resize_exact(size, size, image::imageops::FilterType::Triangle)
        }
    };
    let open = |map: &str| image::open(file(map)).ok().map(fit);
    let color = open("Color")?.to_rgba8();
    let normal = open("NormalGL")?.to_rgba8();
    let ao = open("AmbientOcclusion").map(|i| i.to_luma8());
    let rough = open("Roughness")?.to_luma8();
    let height = open("Displacement")?.to_luma8();
    let n = (size * size) as usize;
    let mut orh = vec![255u8; n * 4];
    for i in 0..n {
        orh[i * 4] = ao.as_ref().map_or(255, |a| a.as_raw()[i]);
        orh[i * 4 + 1] = rough.as_raw()[i];
        orh[i * 4 + 2] = height.as_raw()[i];
    }
    Some(Layer { albedo: color.into_raw(), normal: normal.into_raw(), orh })
}

fn flat_layer(rgb: [u8; 3], size: u32) -> Layer {
    let n = (size * size) as usize;
    let fill = |px: [u8; 4]| px.iter().copied().cycle().take(n * 4).collect::<Vec<u8>>();
    Layer {
        albedo: fill([rgb[0], rgb[1], rgb[2], 255]),
        normal: fill([128, 128, 255, 255]),
        orh: fill([255, 200, 128, 255]),
    }
}

/// Load every material (in parallel). Missing ones become flat colours.
pub fn load(dir: &Path) -> Materials {
    let size = 2048;
    let layers: Vec<Option<Layer>> = std::thread::scope(|s| {
        let handles: Vec<_> =
            SLOTS.iter().map(|&(slot, id, _)| s.spawn(move || load_layer(dir, slot, id, size))).collect();
        handles.into_iter().map(|h| h.join().ok().flatten()).collect()
    });
    let loaded: Vec<&'static str> =
        SLOTS.iter().zip(&layers).filter(|(_, l)| l.is_some()).map(|(s, _)| s.1).collect();
    // Without any texture, don't spend 200 MB on flat colours.
    let size = if loaded.is_empty() { 4 } else { size };
    let mut m = Materials { size, layers: SLOTS.len() as u32, albedo: vec![], normal: vec![], orh: vec![], loaded };
    for (l, slot) in layers.into_iter().zip(SLOTS) {
        let l = l.unwrap_or_else(|| flat_layer(slot.2, size));
        m.albedo.extend_from_slice(&l.albedo);
        m.normal.extend_from_slice(&l.normal);
        m.orh.extend_from_slice(&l.orh);
    }
    m
}

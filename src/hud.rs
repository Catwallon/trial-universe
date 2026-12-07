//! Debug text on screen (shaders/hud.frag): lines of text turned into glyph indices of
//! the shader's 3×5 font, packed 4 per u32 into the frame uniforms.

/// Characters per line (multiple of 16) and lines.
pub const CHARS: usize = 80;
pub const LINES: usize = 2;

const GLYPHS: &str = " 0123456789.:/-()ABCDEFGHIJKLMNOPQRSTUVWXYZ";

/// Glyph indices of the lines (uppercased; unknown characters become spaces), packed,
/// and the length of the longest line.
pub fn pack(lines: &[&str]) -> ([u32; CHARS * LINES / 4], u32) {
    let mut out = [0u32; CHARS * LINES / 4];
    let mut width = 0;
    for (r, s) in lines.iter().take(LINES).enumerate() {
        for (i, c) in s.chars().take(CHARS).enumerate() {
            let g = GLYPHS.find(c.to_ascii_uppercase()).unwrap_or(0) as u32;
            let k = r * CHARS + i;
            out[k / 4] |= g << (8 * (k % 4));
            width = width.max(i as u32 + 1);
        }
    }
    (out, width)
}


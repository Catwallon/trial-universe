#version 460
// Debug text, top left (src/main.rs builds the line): a 3×5 bitmap font, glyph indices
// (src/hud.rs) packed 4 per uint in the frame uniforms; drawn over the box of hud.vert.
#include "frame.glsl"
#define HUD_CHARS 80

layout(push_constant) uniform PC {
    mat4 viewProj;
    vec4 sunDir;
    vec4 target;
    vec4 params; // xy: viewport
    vec4 camPos;
} pc;

layout(location = 0) out vec4 outColor;

const uint FONT[43] = uint[](0u, 31599u, 29850u, 29671u, 31143u, 18925u, 31183u, 31695u, 9383u, 31727u, 31215u, 8192u, 1040u, 4772u, 448u, 8778u, 10530u, 23530u, 15083u, 25166u, 15211u, 29391u, 4815u, 27470u, 23533u, 29847u, 11044u, 23277u, 29257u, 23549u, 23403u, 11114u, 4843u, 26474u, 23275u, 14478u, 9367u, 31597u, 11117u, 24557u, 23213u, 9389u, 29351u);

const float PX = 3.0;         // screen pixels per font pixel
const vec2 ORIGIN = vec2(10.0);

void main() {
    vec2 p = (gl_FragCoord.xy - ORIGIN) / PX;
    // Cells of 4×7 font pixels (glyph 3×5 plus spacing), one dark backing box.
    int col = int(floor(p.x / 4.0));
    int row = int(floor(p.y / 7.0));
    vec2 in_cell = vec2(p.x - float(col) * 4.0, p.y - float(row) * 7.0);
    uint g = 0u;
    if (col >= 0 && col < HUD_CHARS && row >= 0 && row < int(frame.textLen.y)) {
        int k = row * HUD_CHARS + col;
        uint w = frame.text[k >> 4][(k >> 2) & 3];
        g = (w >> ((k & 3) * 8)) & 255u;
    }
    ivec2 f = ivec2(floor(in_cell)) - ivec2(0, 1);
    bool on = g < uint(FONT.length()) && f.x >= 0 && f.x < 3 && f.y >= 0 && f.y < 5
        && ((FONT[g] >> uint(f.y * 3 + f.x)) & 1u) != 0u;
    outColor = on ? vec4(1.0, 0.95, 0.6, 1.0) : vec4(0.0, 0.0, 0.0, 0.55);
}

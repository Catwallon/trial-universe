#version 460
// Debug text box, top left: one quad over the line (shaders/hud.frag draws the glyphs).
#include "frame.glsl"

layout(push_constant) uniform PC {
    mat4 viewProj;
    vec4 sunDir;
    vec4 target;
    vec4 params; // xy: viewport
    vec4 camPos;
} pc;

void main() {
    const ivec2 C[6] = ivec2[](ivec2(0, 0), ivec2(1, 0), ivec2(1, 1), ivec2(0, 0), ivec2(1, 1), ivec2(0, 1));
    // 10 px from the corner, 12 px per character, 21 px per line (3×5 font at ×3, see hud.frag).
    vec2 size = vec2(float(frame.textLen.x) * 12.0 + 3.0, float(frame.textLen.y) * 21.0);
    vec2 px = vec2(10.0) + vec2(C[gl_VertexIndex]) * size;
    gl_Position = vec4(px / pc.params.xy * 2.0 - 1.0, 0.0, 1.0);
}

#version 460
#extension GL_GOOGLE_include_directive : require
// Voxel structures: one material per voxel from a fixed palette (mirrors the indices of
// src/structure.rs), GGX lighting with sky reflections, baked voxel occlusion, panel
// seams along the voxel faces (which follow the deformed corners), self-lit windows and
// lights, aerial perspective.

layout(location = 0) in vec3 vRel;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec3 vLocal;
layout(location = 3) in vec3 vModelN;
layout(location = 4) in float vAO;
layout(location = 5) flat in vec3 vUp;

layout(push_constant) uniform PC {
    mat4 viewProj;
    vec4 sunDir;
    vec4 target;
    vec4 params; // xy: viewport, z: level of detail, w: sea level
    vec4 camPos;
} pc;

layout(early_fragment_tests) in;
layout(location = 0) out vec4 outColor;

#include "common.glsl"
#include "structure_mats.glsl"
#define AP_LUT
#define AP_VIEWPORT pc.params.xy
layout(set = 0, binding = 18) uniform sampler3D apIns;
layout(set = 0, binding = 19) uniform sampler3D apTr;
#include "ap.glsl"
#include "atmosphere.glsl"

// Palette (linear): empty, concrete, ceramic panel, dark metal, glass, lit window
// (warm), cyan light strip, red beacon, gold, landing-pad yellow, grille, lamp, stone,
// lit window (cool).
const vec3 ALBEDO[14] = vec3[](
    vec3(0.0), vec3(0.20, 0.20, 0.21), vec3(0.42, 0.43, 0.45), vec3(0.20, 0.21, 0.23),
    vec3(0.015, 0.02, 0.03), vec3(0.02), vec3(0.02), vec3(0.05),
    vec3(0.80, 0.55, 0.22), vec3(0.60, 0.42, 0.04), vec3(0.06, 0.06, 0.065), vec3(0.3),
    vec3(0.11, 0.105, 0.10), vec3(0.02));
const float ROUGH[14] = float[](1.0, 0.85, 0.42, 0.38, 0.06, 0.06, 0.3, 0.3, 0.3, 0.6, 0.75, 0.3, 0.9, 0.06);
const float METAL[14] = float[](0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.3, 0.0, 0.0, 0.0);
const vec3 EMIT[14] = vec3[](
    vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0),
    vec3(0.0), vec3(1.0, 0.62, 0.30) * 1.6, vec3(0.15, 0.75, 1.0) * 3.0, vec3(1.0, 0.05, 0.02) * 6.0,
    vec3(0.0), vec3(0.0), vec3(0.0), vec3(1.0, 0.92, 0.80) * 3.0,
    vec3(0.0), vec3(0.55, 0.75, 1.0) * 1.4);

const vec3 SKY = vec3(0.32, 0.45, 0.68) * 0.7;
const vec3 BOUNCE = vec3(0.16, 0.13, 0.10) * 0.6;
void main() {
    // Material of the voxel under the surface (the mesh is simplified across voxels).
    ivec3 vox;
    uint m = min(voxelUnder(vLocal, vModelN, uint(pc.params.z), vox), 13u);
    vec3 N = normalize(vNormal);
    vec3 up = normalize(vUp);
    vec3 V = normalize(-vRel);
    vec3 L = pc.sunDir.xyz;
    vec3 world = pc.camPos.xyz + vRel;

    // The finest voxel grid on the two axes across the surface's main direction, and
    // the voxel the surface belongs to.
    vec3 q = (vLocal - matBox.xyz) / matBox.w;
    vec3 an = abs(vModelN);
    vec2 g = an.x > an.y && an.x > an.z ? q.yz : an.y > an.z ? q.xz : q.xy;
    vec3 cell = vec3(vox);
    // Panel seams along the voxel grid, faded out before they alias.
    vec2 fw = fwidth(g);
    vec2 e = abs(fract(g + 0.5) - 0.5);
    vec2 seam2 = 1.0 - smoothstep(fw * 0.5, fw * 0.5 + 0.06, e);
    float seam = max(seam2.x, seam2.y) * (1.0 - smoothstep(0.08, 0.35, max(fw.x, fw.y)));

    vec3 albedo = ALBEDO[m];
    float rough = ROUGH[m];
    float metal = METAL[m];
    vec3 emit = EMIT[m];
    bool lit = dot(emit, emit) > 0.0;
    if (!lit && m != 4u) {
        // Per-voxel tint: no two panels quite alike.
        albedo *= 0.86 + 0.28 * hash13(cell + 0.37);
        albedo *= 1.0 - 0.45 * seam;
    }

    // --- GGX + Lambert, sun + sky; metals tint their reflections.
    vec3 F0 = mix(vec3(0.04), albedo, metal);
    vec3 diff = albedo * (1.0 - metal);
    float ndl = max(dot(N, L), 0.0);
    float ndv = max(dot(N, V), 1e-4);
    vec3 H = normalize(V + L);
    float ndh = max(dot(N, H), 0.0);
    float a2 = max(rough * rough, 0.002);
    a2 *= a2;
    float D = a2 / (3.14159 * pow(ndh * ndh * (a2 - 1.0) + 1.0, 2.0));
    float k = (rough + 1.0) * (rough + 1.0) / 8.0;
    float G = ndv / (ndv * (1.0 - k) + k) * ndl / (ndl * (1.0 - k) + k);
    vec3 F = F0 + (1.0 - F0) * pow(1.0 - max(dot(H, V), 0.0), 5.0);
    vec3 spec = D * G * F / max(4.0 * ndv * ndl, 1e-4);
    vec3 sun = sunAt(EARTH, world, L);
    float daylight = smoothstep(-0.12, 0.25, dot(up, L));
    float ao = mix(0.28, 1.0, vAO);
    vec3 direct = (diff * (1.0 - F) + spec) * sun * ndl;
    vec3 ambient = diff * mix(BOUNCE, SKY, dot(N, up) * 0.5 + 0.5) * daylight * ao;
    // Sky / ground reflected by glossy surfaces (glass, metal).
    vec3 R = reflect(-V, N);
    float ru = dot(R, up);
    vec3 env = mix(BOUNCE * 0.8, mix(SKY * 1.6, SKY * 0.9, clamp(ru, 0.0, 1.0)), smoothstep(-0.05, 0.05, ru)) * daylight;
    vec3 Fv = F0 + (1.0 - F0) * pow(1.0 - ndv, 5.0);
    vec3 col = direct + ambient + env * Fv * (1.0 - rough) * (1.0 - rough) * ao;
    // Self-lit: dimmer by day (the eye adapts), each bay a little different.
    if (lit) {
        float glow = m == 5u || m == 13u ? 0.75 + 0.25 * hash13(cell) : 1.0;
        col += emit * glow * mix(1.0, 0.35, daylight) * (1.0 - 0.3 * seam);
    }

    bool camUnder = length(pc.camPos.xyz) - pc.camPos.w < pc.params.w;
    if (!camUnder) col = aerial(col, pc.camPos.xyz, vRel, EARTH, L, ign(gl_FragCoord.xy));
    col = aces(col);

    vec2 c = abs(gl_FragCoord.xy - pc.params.xy * 0.5);
    if ((c.x < 1.0 && c.y < 9.0) || (c.y < 1.0 && c.x < 9.0)) col = vec3(1.0) - col;
    outColor = vec4(col, 1.0);
}

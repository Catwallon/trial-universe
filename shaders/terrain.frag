#version 460
#extension GL_GOOGLE_include_directive : require
// Terrain shading: plain colours per surface (grass, sand, rock, snow) blended at
// landscape scale (never per voxel), cascaded soft sun shadows from the relief and the
// trees, GGX lighting, ACES tone mapping.

layout(location = 0) in vec3 vRel;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec2 vGrid;
layout(location = 3) flat in ivec3 vOriginFace;
layout(location = 4) in float vAlt;
layout(location = 5) in vec3 vUp;
layout(location = 6) in float vSlope;
layout(location = 8) in float vArid;
layout(location = 9) in float vForest;

layout(push_constant) uniform PC {
    mat4 viewProj;
    vec4 sunDir; // w: time (s)
    vec4 target;
    vec4 params; // xy: viewport, w: sea level
    vec4 camPos;
} pc;

// Drawn after the depth prepass (depth EQUAL, no writes): only the visible surface
// is shaded, tested before the shader runs.
layout(early_fragment_tests) in;

layout(location = 0) out vec4 outColor;

#include "common.glsl"
#define AP_LUT
#define AP_VIEWPORT pc.params.xy
layout(set = 0, binding = 18) uniform sampler3D apIns;
layout(set = 0, binding = 19) uniform sampler3D apTr;
#include "ap.glsl"
#include "atmosphere.glsl"
#include "shadow.glsl"

// Roughness per slot: vegetation and sand are never glossy.
const float ROUGH[4] = float[](0.85, 0.75, 0.6, 0.45);
const vec3 SKY = vec3(0.32, 0.45, 0.68) * 0.7;
const vec3 BOUNCE = vec3(0.16, 0.13, 0.10) * 0.6;

void main() {
    vec3 N = normalize(vNormal);
    vec3 up = normalize(vUp);
    vec3 V = normalize(-vRel);
    vec3 L = pc.sunDir.xyz;
    float dist = length(vRel);
    int planet = planetOf(vOriginFace.z);
    int L0 = 4 * planet; // this planet's first colour
    float sea = planet == EARTH ? pc.params.w : 0.0;

    // --- surface weights: continuous, from landscape-scale inputs only, boundaries
    // broken up by noise.
    vec4 t = vec4(vAlt - sea, vSlope, abs(dot(up, POLE)), vArid);
    vec4 w = surfaceWeights(planet, t, boundaryNoise(pc.camPos.xyz + vRel));
    w /= max(w.x + w.y + w.z + w.w, 1e-4);
    vec3 albedo = vec3(0.0);
    float rough = 0.0;
    for (int m = 0; m < 4; m++) {
        albedo += SURFACE_COLOR[L0 + m] * w[m];
        rough += ROUGH[m] * w[m];
    }
    // Beyond the trees' draw distance, forests show as a dark canopy tint on grass.
    float canopy = vForest * w[GRASS] * smoothstep(900.0, 1500.0, dist);
    albedo = mix(albedo, vec3(0.018, 0.035, 0.016), canopy * 0.85);

    // --- GGX + Lambert, sun + sky.
    float ndl = max(dot(N, L), 0.0);
    float ndv = max(dot(N, V), 1e-4);
    vec3 H = normalize(V + L);
    float ndh = max(dot(N, H), 0.0);
    float a2 = max(rough * rough, 0.02);
    a2 *= a2;
    float D = a2 / (3.14159 * pow(ndh * ndh * (a2 - 1.0) + 1.0, 2.0));
    float k = (rough + 1.0) * (rough + 1.0) / 8.0;
    float G = ndv / (ndv * (1.0 - k) + k) * ndl / (ndl * (1.0 - k) + k);
    float F = 0.04 + 0.96 * pow(1.0 - max(dot(H, V), 0.0), 5.0);
    float spec = D * G * F / max(4.0 * ndv * ndl, 1e-4);
    // Sunlight filtered by the air above this point (warmer and dimmer low on the
    // horizon, gone in the planet's shadow); skylight fades through twilight.
    vec3 world = pc.camPos.xyz + vRel;
    vec3 sun = sunAt(planet, world, L);
    float daylight = smoothstep(-0.12, 0.25, dot(up, L));
    // Sun shadows (relief, trees), only where direct sunlight arrives.
    float shadow = 1.0;
    if (ndl > 0.0 && max(sun.r, max(sun.g, sun.b)) > 0.0) shadow = sunShadow(vRel, N, L, gl_FragCoord.xy);
    // Canopy: under forests (they grow on grass) the trees above hide part of the sky
    // (their direct shadows are in the shadow maps).
    float under = vForest * w[GRASS] * (1.0 - smoothstep(900.0, 1500.0, dist));
    vec3 direct = (albedo * (1.0 - F) + spec) * sun * ndl * shadow;
    vec3 ambient = albedo * mix(BOUNCE, SKY, dot(N, up) * 0.5 + 0.5) * daylight * (1.0 - 0.45 * under);
    vec3 col = direct + ambient;

    // --- aerial perspective: air between the camera and this point (not under the sea).
    bool camUnder = length(pc.camPos.xyz) - pc.camPos.w < sea;
    if (!camUnder) col = aerial(col, pc.camPos.xyz, vRel, planet, L, ign(gl_FragCoord.xy));

    // --- picked corner highlight.
    if (pc.target.w > 0.0) {
        float dt = length(vRel - pc.target.xyz);
        col = mix(col, vec3(4.0, 0.4, 0.3), 1.0 - smoothstep(pc.target.w * 0.85, pc.target.w, dt));
    }

    col = aces(col);

    // --- crosshair.
    vec2 c = abs(gl_FragCoord.xy - pc.params.xy * 0.5);
    if ((c.x < 1.0 && c.y < 9.0) || (c.y < 1.0 && c.x < 9.0)) col = vec3(1.0) - col;
    outColor = vec4(col, 1.0);
}

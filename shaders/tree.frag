#version 460
#extension GL_GOOGLE_include_directive : require
// Pine bark / needles / billboards: alpha-tested PBR with needle translucency.

layout(location = 0) in vec3 vRel;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec2 vUV;
layout(location = 3) flat in int vMat; // 0 bark, 1 needles, 2 + species: billboard
layout(location = 4) in float vAO;
layout(location = 5) in vec3 vUp;

layout(push_constant) uniform PC {
    mat4 viewProj;
    vec4 sunDir;
    vec4 target;
    vec4 params;
    vec4 camPos;
} pc;

// Layers: 0 bark, 1 needles. Maps: albedo (alpha = opacity), normal, (AO, rough, SSS).
layout(set = 0, binding = 4) uniform sampler2DArray detAlbedo;
layout(set = 0, binding = 5) uniform sampler2DArray detNormal;
layout(set = 0, binding = 6) uniform sampler2DArray detOrs;
// One layer per species.
layout(set = 0, binding = 7) uniform sampler2DArray bbAlbedo;
layout(set = 0, binding = 8) uniform sampler2DArray bbNormal;
layout(set = 0, binding = 9) uniform sampler2DArray bbOrs;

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

const vec3 SKY = vec3(0.32, 0.45, 0.68) * 0.7;
const vec3 BOUNCE = vec3(0.16, 0.13, 0.10) * 0.6;

void main() {
    bool bb = vMat >= 2;
    vec3 uvw = vec3(vUV, float(bb ? vMat - 2 : vMat));
    vec4 a = bb ? texture(bbAlbedo, uvw) : texture(detAlbedo, uvw);
    // Alpha-tested foliage thins out in small mips (averaged coverage drops below the
    // threshold): boost alpha with the mip level so trees stay full at a distance.
    float lod = bb ? textureQueryLod(bbAlbedo, vUV).x : textureQueryLod(detAlbedo, vUV).x;
    a.a *= 1.0 + max(lod, 0.0) * 0.25;
    if (a.a < 0.5) discard;
    vec3 nt = (bb ? texture(bbNormal, uvw) : texture(detNormal, uvw)).xyz * 2.0 - 1.0;
    nt.y = -nt.y; // OpenGL-convention normal map, v flipped at conversion
    vec3 ors = (bb ? texture(bbOrs, uvw) : texture(detOrs, uvw)).rgb;

    vec3 N = normalize(vNormal);
    if (!gl_FrontFacing) N = -N; // two-sided leaves
    vec3 dp1 = dFdx(vRel), dp2 = dFdy(vRel);
    vec2 du1 = dFdx(vUV), du2 = dFdy(vUV);
    vec3 dp2perp = cross(dp2, N), dp1perp = cross(N, dp1);
    vec3 T = dp2perp * du1.x + dp1perp * du2.x;
    vec3 B = dp2perp * du1.y + dp1perp * du2.y;
    float im = inversesqrt(max(max(dot(T, T), dot(B, B)), 1e-30));
    vec3 Nw = normalize(mat3(T * im, B * im, N) * nt);

    vec3 V = normalize(-vRel);
    vec3 L = pc.sunDir.xyz;
    vec3 up = normalize(vUp);
    float ndl = max(dot(Nw, L), 0.0);
    vec3 H = normalize(V + L);
    float rough = max(ors.g, 0.45);
    float a2 = rough * rough * rough * rough;
    float ndh = max(dot(Nw, H), 0.0);
    float D = a2 / (3.14159 * pow(ndh * ndh * (a2 - 1.0) + 1.0, 2.0));
    float F = 0.04 + 0.96 * pow(1.0 - max(dot(H, V), 0.0), 5.0);
    float spec = D * F * 0.25 * ndl;

    // Light through the needles (back-lit glow), weighted by the subsurface map.
    float back = max(dot(-Nw, L), 0.0);
    float forwardScatter = pow(max(dot(V, -L), 0.0), 4.0);
    vec3 trans = a.rgb * ors.b * (0.2 * back + 0.5 * forwardScatter) * vec3(0.85, 1.0, 0.7);

    // Sun shadows: other trees, the relief, and the tree's own branches above. The
    // receiver offset goes to the lit side of thin two-sided needle cards.
    vec3 Ng = dot(N, L) < 0.0 ? -N : N;
    float shadow = sunShadow(vRel, Ng, L, gl_FragCoord.xy);

    float ao = ors.r * mix(0.35, 1.0, vAO);
    // Sunlight filtered by the air, skylight fading at twilight, aerial perspective.
    vec3 sun = sunAt(EARTH, pc.camPos.xyz + vRel, L);
    float daylight = smoothstep(-0.12, 0.25, dot(up, L));
    vec3 ambient = a.rgb * mix(BOUNCE, SKY, dot(Nw, up) * 0.5 + 0.5) * ao * daylight;
    vec3 col = (a.rgb * ndl + spec + trans) * sun * shadow * mix(0.6, 1.0, ao) + ambient;
    float dist = length(vRel);
    col = aerial(col, pc.camPos.xyz, vRel, EARTH, L, ign(gl_FragCoord.xy));
    outColor = vec4(aces(col), 1.0);
}

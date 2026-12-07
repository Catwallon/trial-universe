#version 460
#extension GL_GOOGLE_include_directive : require
// Rock: PBR (scanned albedo, normal, roughness), lit like the terrain: sun shadows,
// sunlight filtered by the air, aerial perspective.

layout(location = 0) in vec3 vRel;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec2 vUV;
layout(location = 3) in vec3 vUp;

layout(push_constant) uniform PC {
    mat4 viewProj;
    vec4 sunDir;
    vec4 target;
    vec4 params;
    vec4 camPos;
} pc;

layout(set = 0, binding = 13) uniform sampler2DArray rockAlbedo;
layout(set = 0, binding = 14) uniform sampler2DArray rockNormal;
layout(set = 0, binding = 15) uniform sampler2DArray rockOrs; // AO, roughness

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
    vec3 uvw = vec3(vUV, 0.0);
    vec3 albedo = texture(rockAlbedo, uvw).rgb;
    // Pull the scan's warm brown toward the cool grey of the terrain rock.
    float luma = dot(albedo, vec3(0.2126, 0.7152, 0.0722));
    albedo = mix(albedo, luma * vec3(0.93, 0.97, 1.05), 0.4);
    vec3 nt = texture(rockNormal, uvw).xyz * 2.0 - 1.0;
    nt.y = -nt.y; // OpenGL-convention normal map, v flipped at conversion
    float rough = max(texture(rockOrs, uvw).g, 0.35);

    vec3 N = normalize(vNormal);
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
    float ndv = max(dot(Nw, V), 1e-4);
    vec3 H = normalize(V + L);
    float ndh = max(dot(Nw, H), 0.0);
    vec3 dnx = dFdx(Nw), dny = dFdy(Nw);
    float a2 = rough * rough;
    a2 = min(a2 * a2 + min(2.0 * (dot(dnx, dnx) + dot(dny, dny)), 0.18), 1.0);
    float D = a2 / (3.14159 * pow(ndh * ndh * (a2 - 1.0) + 1.0, 2.0));
    float k = (rough + 1.0) * (rough + 1.0) / 8.0;
    float G = ndv / (ndv * (1.0 - k) + k) * ndl / (ndl * (1.0 - k) + k);
    float F = 0.04 + 0.96 * pow(1.0 - max(dot(H, V), 0.0), 5.0);
    float spec = D * G * F / max(4.0 * ndv * ndl, 1e-4);
    float shadow = sunShadow(vRel, N, L, gl_FragCoord.xy);
    vec3 sun = sunAt(EARTH, pc.camPos.xyz + vRel, L);
    float daylight = smoothstep(-0.12, 0.25, dot(up, L));
    // Faces turned to the ground get less sky (cheap occlusion for half-buried rocks).
    float sky = dot(Nw, up) * 0.5 + 0.5;
    vec3 col = (albedo * (1.0 - F) + spec) * sun * ndl * shadow
             + albedo * mix(BOUNCE, SKY, sky) * mix(0.5, 1.0, sky) * daylight;
    float dist = length(vRel);
    col = aerial(col, pc.camPos.xyz, vRel, EARTH, L, ign(gl_FragCoord.xy));
    outColor = vec4(aces(col), 1.0);
}

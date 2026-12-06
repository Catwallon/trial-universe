#version 460
#extension GL_GOOGLE_include_directive : require
// Terrain shading: PBR materials (grass, sand, rock, snow) with natural, height-blended
// transitions decided at landscape scale (never per voxel), real-scale
// CC0 textures (ambientCG), height-map self-shadowing up close (the relief itself is
// real geometry, displaced by the tessellation stage), cascaded soft sun shadows from
// the relief and the trees, GGX lighting, ACES tone mapping.

layout(location = 0) in vec3 vRel;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec2 vGrid;
layout(location = 3) flat in ivec3 vOriginFace;
layout(location = 4) in float vAlt;
layout(location = 5) in vec3 vUp;
layout(location = 6) in float vSlope;
layout(location = 8) in float vArid;
layout(location = 9) in float vForest;
layout(location = 10) in float vDisp;

layout(push_constant) uniform PC {
    mat4 viewProj;
    vec4 sunDir; // w: time (s)
    vec4 target;
    vec4 params; // xy: viewport, z: grid mode (0 off, 1 voxels, 2 voxels + blocks), w: sea level
    vec4 camPos;
} pc;

layout(set = 0, binding = 1) uniform sampler2DArray texAlbedo;
layout(set = 0, binding = 2) uniform sampler2DArray texNormal;
layout(set = 0, binding = 3) uniform sampler2DArray texOrh; // AO, roughness, height

layout(location = 0) out vec4 outColor;

#include "common.glsl"
#include "atmosphere.glsl"
#include "shadow.glsl"
#include "water.glsl"

// Roughness floor per slot: vegetation and sand are never glossy, wet-looking rock is.
const float ROUGH_MIN[4] = float[](0.75, 0.6, 0.35, 0.3);
const vec3 SKY = vec3(0.32, 0.45, 0.68) * 0.7;
const vec3 BOUNCE = vec3(0.16, 0.13, 0.10) * 0.6;

float heightAt(int m, vec2 uv, vec2 dx, vec2 dy) {
    return textureGrad(texOrh, vec3(uv, m), dx, dy).b;
}
// Soft self-shadowing: march through the height map toward the sun (catches the
// shadows of relief finer than the tessellation).
float selfShadow(int m, vec2 uv, float depth, vec3 l, vec2 dx, vec2 dy) {
    if (l.z <= 0.0) return 0.0;
    const int N = 6;
    float depthUV = DISP[m] / (float(PERIOD[m]) * VOXEL_M);
    vec2 dUV = l.xy / max(l.z, 0.1) * depthUV * depth / float(N);
    float layer = depth, s = 1.0;
    for (int i = 1; i <= N; i++) {
        uv += dUV;
        layer -= depth / float(N);
        float d = 1.0 - heightAt(m, uv, dx, dy);
        s = min(s, 1.0 - clamp((layer - d) * 8.0 * (1.0 - float(i) / float(N + 1)), 0.0, 1.0));
    }
    return s;
}

// ---------------------------------------------------------------- lighting
float gridLines(vec2 g, vec2 fw, float widthPx) {
    fw = max(fw, vec2(1e-7));
    vec2 d = abs(fract(g + 0.5) - 0.5) / fw;
    float line = 1.0 - smoothstep(widthPx * 0.5 - 0.5, widthPx * 0.5 + 0.5, min(d.x, d.y));
    return line * (1.0 - smoothstep(0.08, 0.3, max(fw.x, fw.y)));
}

void main() {
    vec3 N = normalize(vNormal);
    vec3 up = normalize(vUp);
    vec3 V = normalize(-vRel);
    vec3 L = pc.sunDir.xyz;
    float dist = length(vRel);
    int planet = planetOf(vOriginFace.z);
    int L0 = 4 * planet; // this planet's first texture layer
    float sea = planet == EARTH ? pc.params.w : 0.0;

    vec2 g = vGrid;
    vec2 gx = dFdxFine(g), gy = dFdyFine(g);

    // --- material weights: continuous, from landscape-scale inputs only, boundaries
    // broken up by noise; height-blended below once the two candidates are sampled.
    vec4 t = vec4(vAlt - sea, vSlope, abs(dot(up, POLE)), vArid);
    vec4 w = surfaceWeights(planet, t, boundaryNoise(pc.camPos.xyz + vRel));

    // --- tangent frame from the lattice coordinates (no stored tangents).
    vec3 dp1 = dFdx(vRel), dp2 = dFdy(vRel);
    vec3 dp2perp = cross(dp2, N), dp1perp = cross(N, dp1);
    vec3 T = dp2perp * gx.x + dp1perp * gy.x;
    vec3 B = dp2perp * gx.y + dp1perp * gy.y;
    float im = inversesqrt(max(max(dot(T, T), dot(B, B)), 1e-30));
    mat3 TBN = mat3(T * im, B * im, N);
    vec3 lts = normalize(transpose(TBN) * L);

    // --- sample materials (height-map self-shadow on the dominant one, up close).
    int dom = 0;
    for (int m = 1; m < 4; m++) {
        if (w[m] > w[dom]) dom = m;
    }
    // Keep the two dominant materials only (≤ 6 texture fetches per pixel).
    int second = dom == 0 ? 1 : 0;
    for (int m = 0; m < 4; m++) {
        if (m != dom && w[m] > w[second]) second = m;
    }
    for (int m = 0; m < 4; m++) {
        if (m != dom && m != second) w[m] = 0.0;
    }
    w /= max(w[dom] + w[second], 1e-4);
    vec2 uvs[4];
    vec4 orh[4];
    vec4 hm = vec4(0.5);
    for (int m = 0; m < 4; m++) {
        if (w[m] <= 0.0) continue; // heightBlend never revives a zero weight
        float P = float(PERIOD[L0 + m]);
        uvs[m] = matUV(L0 + m, vOriginFace.xy, g);
        orh[m] = textureGrad(texOrh, vec3(uvs[m], L0 + m), gx / P, gy / P);
        hm[m] = orh[m].b;
    }
    w = heightBlend(w, hm);
    dom = w[second] > w[dom] ? second : dom;
    float shadowW = 1.0 - smoothstep(6.0, 15.0, dist);
    vec3 albedo = vec3(0.0), nts = vec3(0.0);
    float ao = 0.0, rough = 0.0, shadow = 1.0;
    for (int m = 0; m < 4; m++) {
        if (w[m] < 0.002) continue;
        float P = float(PERIOD[L0 + m]);
        vec2 uv = uvs[m], dx = gx / P, dy = gy / P;
        if (m == dom && shadowW > 0.0) {
            shadow = mix(1.0, selfShadow(L0 + m, uv, 1.0 - hm[m], lts, dx, dy), shadowW);
        }
        vec3 a = textureGrad(texAlbedo, vec3(uv, L0 + m), dx, dy).rgb * TINT[L0 + m];
        vec3 n = textureGrad(texNormal, vec3(uv, L0 + m), dx, dy).xyz * 2.0 - 1.0;
        n.y = -n.y; // OpenGL-convention normal map, Vulkan (top-left) texture origin
        albedo += a * w[m];
        nts += n * w[m];
        ao += orh[m].r * w[m];
        rough += max(orh[m].g, ROUGH_MIN[m]) * w[m];
    }
    vec3 Nw = normalize(TBN * normalize(nts));
    // Beyond the trees' draw distance, forests show as a dark canopy tint on grass.
    float canopy = vForest * w[GRASS] * smoothstep(900.0, 1500.0, dist);
    albedo = mix(albedo, vec3(0.018, 0.035, 0.016), canopy * 0.85);

    // --- GGX + Lambert, sun + sky.
    float ndl = max(dot(Nw, L), 0.0) * smoothstep(-0.05, 0.05, dot(N, L));
    float ndv = max(dot(Nw, V), 1e-4);
    vec3 H = normalize(V + L);
    float ndh = max(dot(Nw, H), 0.0);
    // Geometric specular anti-aliasing: widen the lobe by the normal's variance over
    // the pixel footprint (kills sparkle from minified normal maps).
    vec3 dnx = dFdx(Nw), dny = dFdy(Nw);
    float a2 = max(rough * rough, 0.02);
    a2 = min(a2 * a2 + min(2.0 * (dot(dnx, dnx) + dot(dny, dny)), 0.18), 1.0);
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
    // Sun shadows (relief, trees), looked up on the undisplaced surface: the shadow
    // map holds the plain tiles, the finer relief is the height-map march above.
    shadow *= sunShadow(vRel - N * vDisp, N, L, gl_FragCoord.xy);
    // Canopy: under forests (they grow on grass) the trees above hide part of the sky
    // (their direct shadows are in the shadow maps).
    float under = vForest * w[GRASS] * (1.0 - smoothstep(900.0, 1500.0, dist));
    vec3 direct = (albedo * (1.0 - F) + spec) * sun * ndl * shadow;
    vec3 ambient = albedo * mix(BOUNCE, SKY, dot(Nw, up) * 0.5 + 0.5) * ao * daylight * (1.0 - 0.45 * under);
    // Under the sea: sunlight dimmed by the water above, caustics.
    if (vAlt < sea) {
        vec3 sunF, skyF;
        underwaterLight(sea - vAlt, up, L, vOriginFace.xy, g, pc.sunDir.w, max(length(gx), length(gy)), sunF, skyF);
        direct *= sunF;
        ambient *= skyF;
    }
    vec3 col = direct + ambient;

    // --- camera under the sea: underwater fog instead of air (the surface seen from
    // below, and what lies above it, are handled by the water pass).
    bool camUnder = length(pc.camPos.xyz) - pc.camPos.w < sea;
    if (camUnder && vAlt < sea) {
        vec3 T = exp(-WATER_EXT * dist);
        col = col * T + waterInscatter(sun, dot(up, L), daylight) * (1.0 - T);
    }

    // --- aerial perspective: air between the camera and this point.
    if (!camUnder) col = aerial(col, pc.camPos.xyz, vRel, planet, L, ign(gl_FragCoord.xy));

    // --- voxel borders (G cycles: off / voxels / voxels + 32 & 1024 blocks).
    if (pc.params.z > 0.5) {
        // Contrasting line: light on dark ground (grass), dark on bright (sand, snow).
        float lum = dot(col, vec3(0.2126, 0.7152, 0.0722));
        vec3 ink = lum < 0.25 ? vec3(0.9) : vec3(0.02);
        col = mix(col, ink, gridLines(g, vec2(length(gx), length(gy)), 1.3) * 0.55);
        if (pc.params.z > 1.5) {
            vec2 g32 = g / 32.0, g1k = (g + vec2(vOriginFace.xy & 1023)) / 1024.0;
            col = mix(col, vec3(0.95, 0.55, 0.15), gridLines(g32, fwidth(g32), 1.6) * 0.75);
            col = mix(col, vec3(0.20, 0.75, 1.00), gridLines(g1k, fwidth(g1k), 1.8) * 0.75);
        }
    }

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

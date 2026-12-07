#version 460
#extension GL_GOOGLE_include_directive : require
// Sea shading. The terrain is drawn first; its colour and depth are then copied and read
// here, so the water composites what is behind it itself (opaque output):
// - waves: 48 directional waves (water.glsl), big ones displace the geometry, all of
//   them bend the per-pixel normal; waves below the pixel footprint widen the sun lobe;
// - refraction: the floor seen through the bent surface, attenuated along the real
//   underwater path (Beer-Lambert, per channel: red dies first) plus in-scattering;
// - caustics on the floor, foam on the shore and on breaking crests, light through
//   the crests (subsurface);
// - reflection: screen-space ray march against the terrain depth (hills mirrored in
//   the sea), the atmosphere's sky elsewhere, Fresnel (water IOR 1.333), GGX sun glint
//   (shadowed by the relief and trees); aerial perspective in the distance;
// - seen from below: Snell's window, total internal reflection, underwater fog.

layout(location = 0) in vec3 vRel;  // displaced surface, camera-relative
layout(location = 2) in vec2 vGrid;
layout(location = 3) flat in ivec3 vOriginFace;
layout(location = 4) in float vAlt; // ground altitude under this lattice point (m)
layout(location = 5) in vec3 vUp;
layout(location = 6) in float vSurface; // < 1 on the skirts hanging below tile edges
layout(location = 7) in float vWaveH;
layout(location = 11) in vec3 vFlat; // undisplaced sea surface, camera-relative

layout(push_constant) uniform PC {
    mat4 viewProj;
    vec4 sunDir; // w: time (s)
    vec4 target;
    vec4 params; // xy: viewport, w: sea level (m)
    vec4 camPos; // w: planet radius
} pc;

layout(set = 0, binding = 16) uniform sampler2D sceneColor;
layout(set = 0, binding = 17) uniform sampler2D sceneDepth;

layout(location = 0) out vec4 outColor;

#include "common.glsl"
#define AP_LUT
#define AP_VIEWPORT pc.params.xy
layout(set = 0, binding = 18) uniform sampler3D apIns;
layout(set = 0, binding = 19) uniform sampler3D apTr;
#include "ap.glsl"
#include "atmosphere.glsl"
layout(set = 0, binding = 20) uniform sampler3D skyLut;
#define SKY_LUT_LOOKUP
#include "sky_lut.glsl"
#include "shadow.glsl"
#include "water.glsl"

const float IOR = 1.333;
const float F0 = 0.02;

mat4 invVP;
vec2 viewport;

// The terrain image is tone mapped: back to scene radiance before mixing light.
vec3 acesInv(vec3 y) {
    y = clamp(y, 0.0, 0.985);
    vec3 a = 2.51 - 2.43 * y, b = 0.03 - 0.59 * y, c = -0.14 * y;
    return (-b + sqrt(b * b - 4.0 * a * c)) / (2.0 * a);
}

float sceneD(vec2 uv) {
    ivec2 px = clamp(ivec2(uv * viewport), ivec2(0), ivec2(viewport) - 1);
    return texelFetch(sceneDepth, px, 0).r;
}
vec3 sceneC(vec2 uv) {
    return acesInv(textureLod(sceneColor, uv, 0.0).rgb);
}
vec3 relAt(vec2 uv, float d) {
    vec4 p = invVP * vec4(uv * 2.0 - 1.0, d, 1.0);
    return p.xyz / p.w;
}
// Screen position (xy) and linear depth (z) of a camera-relative point; z <= 0 behind.
vec3 project(vec3 p) {
    vec4 c = pc.viewProj * vec4(p, 1.0);
    return vec3(c.xy / max(c.w, 1e-6) * 0.5 + 0.5, c.w);
}
bool onScreen(vec2 uv) {
    return all(greaterThanEqual(uv, vec2(0.0))) && all(lessThanEqual(uv, vec2(1.0)));
}

// Screen-space reflection: march the reflected ray against the terrain depth buffer
// (steps grow geometrically, then bisection on the crossing).
bool traceSSR(vec3 P, vec3 R, out vec2 hitUV) {
    float stepLen = max(0.008 * length(P), 0.03);
    float t = 0.0, tPrev = 0.0;
    int skySteps = 0;
    for (int i = 0; i < 80; i++) {
        tPrev = t;
        t += stepLen;
        stepLen *= 1.08;
        vec3 s = project(P + R * t);
        if (s.z <= NEAR_M || !onScreen(s.xy)) return false;
        float sd = sceneD(s.xy);
        // Over empty sky for a while: the ray has risen above the land, it hits nothing.
        if (sd <= 0.0) {
            if (++skySteps >= 4) return false;
            continue;
        }
        skySteps = 0;
        float diff = s.z - NEAR_M / sd;
        if (diff > 0.0 && diff < max(2.0 * stepLen, 0.015 * s.z)) {
            float a = tPrev, b = t;
            for (int j = 0; j < 7; j++) {
                float m = 0.5 * (a + b);
                vec3 sm = project(P + R * m);
                float dm = sceneD(sm.xy);
                if (dm > 0.0 && sm.z > NEAR_M / dm) b = m; else a = m;
            }
            hitUV = project(P + R * b).xy;
            return true;
        }
    }
    return false;
}

// Sea foam: a lace of bubbles (Voronoi borders) broken up by noise.
float foamTexture(ivec2 origin, vec2 g, float t, float fw, float n) {
    vec2 drift = vec2(0.25, 0.15) * t;
    float e = voronoiEdge(origin, g + drift, 2, t * 0.35, 303u);
    float lace = line(e, 0.16, 1.2 * fw / 2.0) * 1.3;
    return clamp(lace + (n - 0.45) * 1.2, 0.0, 1.0);
}

float foamNoise(ivec2 o, vec2 g, float t, float fw) {
    vec2 drift = vec2(0.35, 0.22) * t;
    float n = 0.5 * latticeNoise(o, g + drift, 12, 11u)
            + 0.3 * latticeNoise(o, g - drift * 0.7, 4, 12u)
            + 0.2 * mix(latticeNoise(o, g + drift * 1.3, 1, 13u), 0.5, smoothstep(0.3, 0.8, fw));
    return n;
}

vec3 seaUp, seaPoint; // local sea plane (set in main)

// Is the scene point seen at `uv` under the sea plane (by more than `margin` m)?
bool underSea(vec2 uv, float margin) {
    float d = sceneD(uv);
    return d > 0.0 && dot(relAt(uv, d) - seaPoint, seaUp) < -margin;
}

void main() {
    viewport = pc.params.xy;
    invVP = inverse(pc.viewProj);
    float time = pc.sunDir.w;
    float sea = pc.params.w;
    vec3 up = normalize(vUp);
    seaUp = up;
    seaPoint = vFlat;
    vec3 L = pc.sunDir.xyz;
    float sunUp = dot(up, L);
    // Sunlight reaching the sea through the air, shadows of the relief and trees on it,
    // skylight fading through twilight (as on the terrain).
    vec3 world = pc.camPos.xyz + vRel;
    float jitter = ign(gl_FragCoord.xy);
    vec3 sunC = SUN_SPACE * sunTransmittance(EARTH_ATMO, world, L);
    float daylight = smoothstep(-0.12, 0.25, sunUp);
    float shade = sunShadow(vFlat, up, L, gl_FragCoord.xy);
    vec3 skyPos = world + up * 0.5;
    vec3 P = vRel;
    float dist = length(P);
    vec3 V = -P / dist;
    vec2 uv0 = gl_FragCoord.xy / viewport;
    float camSea = length(pc.camPos.xyz) - pc.camPos.w - sea; // camera height over the sea
    ivec2 origin = vOriginFace.xy;

    // --- surface frame: world gradients of the lattice coordinates on the flat sea.
    vec2 g = vGrid;
    vec2 gx = dFdx(g), gy = dFdy(g);
    float fw = max(max(length(gx), length(gy)), 1e-4); // voxels per pixel
    vec3 dp1 = dFdx(vFlat), dp2 = dFdy(vFlat);
    vec3 dp2perp = cross(dp2, up), dp1perp = cross(up, dp1);
    float det = dot(dp1, dp2perp);
    det = abs(det) < 1e-24 ? 1e-24 : det;
    vec3 dGx = (dp2perp * gx.x + dp1perp * gy.x) / det; // ∇(lattice x), voxels per metre
    vec3 dGy = (dp2perp * gx.y + dp1perp * gy.y) / det;

    // --- waves: normal from every wave the pixel can resolve.
    float column = sea - vAlt;
    float lost;
    vec3 w = seaWaves(origin, g, time, 2.5 * fw, column, lost);
    vec3 N = normalize(up - (w.y * dGx + w.z * dGy));
    // Unresolved slopes: rougher sun lobe (Beckmann-style α² = 2σ²).
    float a2 = clamp(0.0006 + 2.0 * lost, 0.0006, 0.6);

    vec3 inscat = waterInscatter(sunC * shade, sunUp, daylight);
    float pLin = project(P).z;
    vec3 col;

    if (camSea >= 0.0) {
        // ============================== seen from above
        float ndv = max(dot(N, V), 1e-3);
        float F = F0 + (1.0 - F0) * pow(1.0 - ndv, 5.0);

        // --- reflection
        vec3 R = reflect(-V, N);
        float rUp = dot(R, up);
        if (rUp < 0.01) R = normalize(R + up * (0.01 - rUp));
        vec3 refl = seaSky(up, R, L);
        vec2 huv;
        // Only where the reflection weighs enough to be seen (grazing views).
        if (F > 0.05 && traceSSR(P, R, huv)) {
            float edge = smoothstep(0.0, 0.06, min(min(huv.x, 1.0 - huv.x), min(huv.y, 1.0 - huv.y)));
            refl = mix(refl, sceneC(huv), edge);
        }

        // --- refraction: where the bent ray meets the floor (one fixed-point step from
        // the straight-through floor distance), rejected if it lands on something above
        // the sea (the shore).
        float d0 = sceneD(uv0);
        vec3 floor0 = d0 > 0.0 ? relAt(uv0, d0) : P - V * 1e4;
        float dv0 = max(dot(vFlat - floor0, up), 0.0); // straight-down depth under this pixel
        vec3 Rr = refract(-V, N, 1.0 / IOR);
        vec2 uv1 = uv0;
        vec3 s1 = project(P + Rr * min(distance(floor0, P), 40.0));
        if (s1.z > NEAR_M && onScreen(s1.xy)) {
            if (underSea(s1.xy, 0.0)) uv1 = s1.xy;
        }
        float d1 = sceneD(uv1);
        vec3 floorP = d1 > 0.0 ? relAt(uv1, d1) : P + Rr * 1e4;
        float Lv = distance(floorP, P);           // underwater view path
        // The floor blurs with the water it is seen through (forward scattering, the
        // moving surface): disk of taps, skipping anything above the water.
        vec3 floorC = sceneC(uv1);
        float blurR = min(0.02 * Lv / max(pLin, 0.1), 0.025);
        if (blurR * viewport.y > 1.0) {
            float wsum = 1.0;
            float rot = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) * TAU;
            for (int i = 0; i < 8; i++) {
                float a = rot + float(i) * 2.39996, r = blurR * sqrt((float(i) + 0.5) / 8.0);
                vec2 u = uv1 + r * vec2(cos(a), sin(a)) * vec2(viewport.y / viewport.x, 1.0);
                if (underSea(u, 0.0)) {
                    floorC += sceneC(u);
                    wsum += 1.0;
                }
            }
            floorC /= wsum;
        }

        // The floor already carries the light that reached it (terrain shader: dimmed
        // with depth, caustics); now the way back up, and the glow of the water itself.
        vec3 Tview = exp(-WATER_EXT * Lv);
        vec3 refr = floorC * Tview + inscat * (1.0 - Tview);

        // Light through the thin wave crests, toward the sun.
        float crest = clamp(w.x / 0.35, 0.0, 1.0);
        float through = pow(max(dot(V, -normalize(L + N * 0.5)), 0.0), 4.0);
        refr += vec3(0.04, 0.32, 0.26) * sunC * shade * 0.12 * through * crest * smoothstep(0.0, 0.3, sunUp);

        col = mix(refr, refl, F);

        // --- sun glint (GGX).
        vec3 H = normalize(V + L);
        float ndl = max(dot(N, L), 0.0), ndh = max(dot(N, H), 0.0);
        float D = a2 / (3.14159 * pow(ndh * ndh * (a2 - 1.0) + 1.0, 2.0));
        float k = sqrt(a2) * 0.5;
        float G = ndv / (ndv * (1.0 - k) + k) * ndl / (ndl * (1.0 - k) + k);
        float Fs = F0 + (1.0 - F0) * pow(1.0 - max(dot(H, V), 0.0), 5.0);
        vec3 spec = sunC * shade * D * G * Fs / max(4.0 * ndv, 1e-3);

        // --- foam: swash on the beach, surf lines rolling in, breaking crests.
        float n = foamNoise(origin, g, time, fw);
        float tex = foamTexture(origin, g, time, fw, n);
        // Swash: a thin solid rim, then lace thinning out over ~40 cm of depth.
        float rim = 1.0 - smoothstep(0.0, 0.06 + 0.04 * n, dv0);
        float edgeFoam = max(rim * 0.9, (1.0 - smoothstep(0.0, 0.25 + 0.25 * n, dv0)) * tex);
        // Surf: lines of broken water rolling toward the beach.
        float surf = sin(dv0 * 4.0 + time * 1.3 + n * 4.0);
        float surfFoam = smoothstep(0.4, 0.95, surf) * (1.0 - smoothstep(0.2, 2.2, dv0)) * tex;
        // Whitecaps on the highest crests.
        float capFoam = smoothstep(0.45, 0.8, w.x) * smoothstep(0.55, 0.8, n) * tex;
        float foam = clamp(max(max(edgeFoam, surfFoam), capFoam), 0.0, 0.95);
        vec3 foamC = vec3(0.86, 0.89, 0.90) * (sunC * shade * max(dot(N, L), 0.0) + SKY_E * 1.2 * daylight);

        col += spec * (1.0 - foam);
        col = mix(col, foamC, foam);
    } else {
        // ============================== seen from below
        vec3 Nd = -N; // toward the camera
        float ndv = max(dot(Nd, V), 1e-3);
        vec3 Rt = refract(-V, Nd, IOR);
        if (dot(Rt, Rt) == 0.0) {
            col = inscat; // total internal reflection: mirrors the water body
        } else {
            float cosT = max(dot(Rt, up), 0.0);
            float F = F0 + (1.0 - F0) * pow(1.0 - cosT, 5.0);
            // What is above the water: on screen (land, or the sky pass) when the bent
            // ray lands there, else the atmosphere.
            vec3 above = seaSky(up, Rt, L) + sunC * shade * 40.0 * pow(max(dot(Rt, L), 0.0), 2000.0);
            vec3 s = project(P + Rt * 30.0);
            if (s.z > NEAR_M && onScreen(s.xy) && !underSea(s.xy, 0.0)) above = sceneC(s.xy);
            col = mix(above, inscat, F);
        }
    }
    if (camSea < 0.0) {
        // Underwater stretch between the camera and the surface.
        vec3 T = exp(-WATER_EXT * dist);
        col = col * T + inscat * (1.0 - T);
    } else {
        // Aerial perspective: air between the camera and the sea (and Mars' air, when
        // the sea is seen from there).
        col = aerial(col, pc.camPos.xyz, P, EARTH, L, jitter);
    }

    // Skirts only plug LOD cracks seen from above; from below they would be curtains.
    if (camSea < 0.0 && vSurface < 0.999) discard;

    col = aces(col);
    // Crosshair (the terrain pass drew it, but the water covers it).
    vec2 c = abs(gl_FragCoord.xy - viewport * 0.5);
    if ((c.x < 1.0 && c.y < 9.0) || (c.y < 1.0 && c.x < 9.0)) col = vec3(1.0) - col;
    outColor = vec4(col, 1.0);
}

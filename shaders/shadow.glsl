// Sun shadows, shared by the terrain, tree and water fragment shaders: 4 cascaded
// shadow maps (src/shadow.rs) filtered as contact-hardening soft shadows (PCSS).
//
// The penumbra is the sun's real one: the sun is a disc of 0.53°, so a shadow edge
// blurs by ~9.3 mm per metre between the occluder and the receiver. A blocker search
// finds the mean occluder distance, then a PCF kernel of that width filters the map
// (hardware depth comparison, bilinear). The kernel is rotated per pixel (interleaved
// gradient noise) to trade banding for fine grain. Taps are compared against the
// receiver's plane (from its geometric normal), not a flat depth: wide kernels on
// sloped ground would otherwise shadow themselves.

layout(set = 0, binding = 10) uniform sampler2DArrayShadow shadowCmp;
layout(set = 0, binding = 11) uniform sampler2DArray shadowRaw;
layout(std140, set = 0, binding = 12) uniform ShadowData {
    mat4 lightVP[4];  // camera-relative position -> light clip (xy in [-1, 1], z in [0, 1])
    vec4 texelWorld;  // metres per texel, per cascade
    vec4 depthRange;  // metres per unit of light depth, per cascade
    vec4 lightRight;  // light-space axes (world)
    vec4 lightUp;
    vec4 params;      // x: map size, y: fade start (m), z: shadow range (m), w: enabled
} sh;

const float SUN_DIAMETER = 0.0093; // radians: penumbra width per metre of occluder distance
const int BLOCKER_TAPS = 12;
const int PCF_TAPS = 16;

vec2 vogelDisk(int i, int n, float phi) {
    float r = sqrt((float(i) + 0.5) / float(n));
    float a = float(i) * 2.39996323 + phi;
    return r * vec2(cos(a), sin(a));
}
float interleavedGradientNoise(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

// N: geometric normal facing the sun's side (for the bias and the receiver plane).
float cascadeShadow(int c, vec3 rel, vec3 N, vec3 L, float phi) {
    float ndl = clamp(dot(N, L), 0.0, 1.0);
    float tw = sh.texelWorld[c];
    // Normal offset: lift the receiver off its own surface, more at grazing sun.
    vec3 p = rel + N * tw * (0.6 + 1.6 * (1.0 - ndl));
    vec4 q = sh.lightVP[c] * vec4(p, 1.0);
    vec2 uv = q.xy * 0.5 + 0.5;
    float z = q.z;
    float texel = 1.0 / sh.params.x;
    float uvPerM = texel / tw;
    float zPerM = 1.0 / sh.depthRange[c];
    // Receiver plane: light depth change per unit of map uv.
    vec2 dz = vec2(dot(N, sh.lightRight.xyz), dot(N, sh.lightUp.xyz)) / max(ndl, 0.25) * (zPerM / uvPerM);
    float bias = 0.5 * tw * zPerM;

    // Blocker search: occluders up to ~25 m above the receiver (larger penumbrae are
    // capped at 32 texels; at least 2 texels so the far cascades still filter).
    float searchUV = clamp(SUN_DIAMETER * 25.0 * uvPerM, 2.0 * texel, 32.0 * texel);
    float sum = 0.0, count = 0.0;
    for (int i = 0; i < BLOCKER_TAPS; i++) {
        vec2 o = vogelDisk(i, BLOCKER_TAPS, phi) * searchUV;
        float d = textureLod(shadowRaw, vec3(uv + o, float(c)), 0.0).r;
        if (d < z + dot(dz, o) - bias) {
            sum += d;
            count += 1.0;
        }
    }
    if (count == 0.0) return 1.0;
    float occluder = max(z - sum / count, 0.0) * sh.depthRange[c]; // metres
    float radiusUV = clamp(occluder * SUN_DIAMETER * 0.5 * uvPerM, texel, searchUV);

    float lit = 0.0;
    for (int i = 0; i < PCF_TAPS; i++) {
        vec2 o = vogelDisk(i, PCF_TAPS, phi) * radiusUV;
        lit += textureGrad(shadowCmp, vec4(uv + o, float(c), z + dot(dz, o) - bias), vec2(0.0), vec2(0.0));
    }
    return lit / float(PCF_TAPS);
}

// 1 = full sun, 0 = in shadow. rel: camera-relative position, N: geometric normal.
float sunShadow(vec3 rel, vec3 N, vec3 L, vec2 fragCoord) {
    if (sh.params.w < 0.5) return 1.0;
    float dist = length(rel);
    if (dist >= sh.params.z) return 1.0;
    float phi = interleavedGradientNoise(fragCoord) * 6.2831853;
    for (int c = 0; c < 4; c++) {
        vec4 q = sh.lightVP[c] * vec4(rel, 1.0);
        float m = max(abs(q.x), abs(q.y));
        if (m < 0.93 && q.z > 0.0 && q.z < 1.0) {
            float s = cascadeShadow(c, rel, N, L, phi);
            // Cross-fade into the next cascade near the edge: no visible seam.
            float blend = c < 3 ? smoothstep(0.78, 0.93, m) : 0.0;
            if (blend > 0.0) s = mix(s, cascadeShadow(c + 1, rel, N, L, phi), blend);
            return mix(s, 1.0, smoothstep(sh.params.y, sh.params.z, dist));
        }
    }
    return 1.0;
}

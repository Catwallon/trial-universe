#version 460
#extension GL_GOOGLE_include_directive : require
// Sky and space: atmospheric scattering, sun disc, star field. Drawn first, under
// everything (no depth test); the terrain covers it.

layout(location = 0) in vec3 vDir;

layout(push_constant) uniform PC {
    mat4 viewProj;
    vec4 sunDir;
    vec4 target;
    vec4 params;
    vec4 camPos;
} pc;

layout(location = 0) out vec4 outColor;

#define ATM_R pc.camPos.w
#include "common.glsl"
#include "atmosphere.glsl"

uvec3 starHash(uvec3 v) { // PCG3D
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}

// Procedural stars: at most one per cell of a 3D grid over the direction sphere,
// magnitudes skewed toward faint ones, black-body-ish tints. Rendered as a pixel-wide
// Gaussian (no aliasing, no flicker when turning).
vec3 stars(vec3 d, float pixAngle) {
    vec3 col = vec3(0.0);
    const float SCALE = 260.0;
    vec3 p = d * SCALE;
    vec3 cell = floor(p);
    // Check the cell and its 7 neighbours on the near side (stars near borders).
    vec3 o = step(vec3(0.5), fract(p)) * 2.0 - 1.0;
    for (int k = 0; k < 8; k++) {
        vec3 c = cell + vec3(k & 1, (k >> 1) & 1, (k >> 2) & 1) * o;
        uvec3 h = starHash(uvec3(ivec3(c) + 4096));
        vec3 r = vec3(h & 0xffffu) / 65535.0;
        if (r.x > 0.03) continue; // star density
        vec3 sp = normalize(c + 0.2 + 0.6 * vec3(h >> 16u) / 65535.0);
        float ang = length(cross(d, sp));
        if (dot(d, sp) < 0.0) continue;
        float mag = pow(r.y, 6.0) * 40.0 + 0.15; // a few bright, many faint
        float temp = r.z;                         // 0 red .. 1 blue
        vec3 tint = mix(vec3(1.0, 0.72, 0.48), vec3(0.70, 0.82, 1.0), temp);
        tint = mix(tint, vec3(1.0), 0.4);
        float s = ang / pixAngle;
        col += tint * mag * exp(-2.0 * s * s) * 0.06;
    }
    return col;
}

void main() {
    vec3 v = normalize(vDir);
    vec3 c = pc.camPos.xyz;
    vec3 l = pc.sunDir.xyz;
    float jitter = ign(gl_FragCoord.xy);

    vec2 g = raySphere(c, v, ATM_R);
    bool ground = g.x > 0.0;
    vec3 ins, tr;
    atmosphere(c, v, ground ? g.x : 1e30, l, 24, jitter, ins, tr);
    vec3 col = ins;

    if (ground) {
        // Only seen through gaps in the terrain while it streams in: plain lit ground.
        vec3 p = c + v * g.x, n = normalize(p);
        col += tr * vec3(0.08, 0.09, 0.06) * SUN_SPACE * max(dot(n, l), 0.0) * sunTransmittance(p, l);
    } else {
        float pixAngle = max(length(dFdx(v)), length(dFdy(v)));
        // Stars drown in the daylight sky (eye adaptation): only visible where the
        // air in front of them is dark, i.e. from high up or in the planet's shadow.
        float skyLum = dot(ins, vec3(0.2126, 0.7152, 0.0722));
        vec3 space = stars(v, pixAngle) * (1.0 - smoothstep(0.002, 0.03, skyLum));
        // Sun disc with limb darkening; radiance = irradiance / solid angle. Bright
        // enough to show through any daylight sky.
        float cs = dot(v, l);
        float fw = pixAngle * 1.5;
        float rad = acos(clamp(cs, -1.0, 1.0)), R = acos(SUN_COS);
        float disc = 1.0 - smoothstep(R - fw, R + fw, rad);
        if (disc > 0.0) {
            float x = clamp(rad / R, 0.0, 1.0);
            float limb = 1.0 - 0.6 * (1.0 - sqrt(max(1.0 - x * x, 0.0)));
            space += disc * limb * SUN_SPACE / (R * R) * 0.02;
        }
        col += tr * space;
        // Glare (light scattered in the eye / lens): a bright core and a wide halo
        // around the sun, from the ground as from space, dimmed and reddened by the air
        // toward the sun, gone once the planet hides it.
        float glare = 0.6 * exp(-rad / 0.012) + 0.05 * exp(-rad / 0.1) + 0.006 * exp(-rad / 0.5);
        col += SUN_SPACE * sunTransmittance(c, l) * glare;
    }

    col = aces(col);
    col += (jitter - 0.5) / 255.0; // dither the gradients
    outColor = vec4(col, 1.0);
}

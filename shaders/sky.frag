#version 460
#extension GL_GOOGLE_include_directive : require
// Sky and space: atmospheric scattering (read from the sky-view table, sky_view.glsl),
// sun disc, star field. Drawn last, only where nothing else was drawn.

layout(location = 0) in vec3 vDir;

layout(push_constant) uniform PC {
    mat4 viewProj;
    vec4 sunDir;
    vec4 target;
    vec4 params;
    vec4 camPos;
} pc;

layout(location = 0) out vec4 outColor;

#include "common.glsl"
#include "atmosphere.glsl"
#include "sky_view.glsl"
layout(set = 0, binding = 20) uniform sampler2D skyView;

// Transmittance of atmosphere `at` along o + v t, t in [0, tMax].
vec3 rayTransmittance(Atmo at, vec3 o, vec3 v, float tMax) {
    vec2 ts = raySphere(o, v, at.R + at.top);
    float t0 = max(ts.x, 0.0), t1 = min(ts.y, tMax);
    if (t1 <= t0) return vec3(1.0);
    return segTransmittance(at, o + v * t0, o + v * t1);
}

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
    vec3 cw = pc.camPos.xyz; // world (= Earth) frame
    vec3 l = pc.sunDir.xyz;
    float jitter = ign(gl_FragCoord.xy);

    // Nearest solid ground along the ray, on either planet.
    float tg = 1e30;
    int gp = -1;
    for (int p = 0; p < 2; p++) {
        Atmo a = atmoOf(p);
        vec2 g = raySphere(cw - a.center, v, a.R);
        if (g.x > 0.0 && g.x < tg) {
            tg = g.x;
            gp = p;
        }
    }

    // Both planets' air along the ray up to that ground: light from the table,
    // transmittance (what shows through: sun, stars, ground) exact.
    vec3 ins = texture(skyView, skyViewUV(skyFrame(cw), v)).rgb;
    vec3 tr = vec3(1.0);
    for (int p = 0; p < 2; p++) {
        Atmo a = atmoOf(p);
        tr *= rayTransmittance(a, cw - a.center, v, tg);
    }
    float skyLum = dot(ins, vec3(0.2126, 0.7152, 0.0722));

    vec3 col;
    if (gp >= 0) {
        // Only seen through gaps in the terrain while it streams in: plain lit ground.
        Atmo a = atmoOf(gp);
        vec3 p = cw - a.center + v * tg, n = normalize(p);
        vec3 base = gp == MARS ? vec3(0.20, 0.10, 0.06) : vec3(0.08, 0.09, 0.06);
        col = base * SUN_SPACE * max(dot(n, l), 0.0) * sunTransmittance(a, p, l);
    } else {
        float pixAngle = max(length(dFdx(v)), length(dFdy(v)));
        vec3 space = stars(v, pixAngle);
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
        // Stars drown in the daylight sky (eye adaptation): only visible where the
        // air in front of them is dark, i.e. from high up or in the planet's shadow.
        space *= 1.0 - smoothstep(0.002, 0.03, skyLum);
        col = space;
    }
    col = col * tr + ins;
    if (gp < 0) {
        // Glare (light scattered in the eye / lens): a bright core and a wide halo
        // around the sun, from the ground as from space, dimmed and reddened by the air
        // toward the sun (both planets'), gone once a planet hides it.
        float rad = acos(clamp(dot(v, l), -1.0, 1.0));
        float glare = 0.6 * exp(-rad / 0.012) + 0.05 * exp(-rad / 0.1) + 0.006 * exp(-rad / 0.5);
        col += SUN_SPACE * sunTransmittance(EARTH_ATMO, cw, l) * sunTransmittance(MARS_ATMO, cw - MARS_CENTER, l) * glare;
    }

    col = aces(col);
    col += (jitter - 0.5) / 255.0; // dither the gradients
    outColor = vec4(col, 1.0);
}

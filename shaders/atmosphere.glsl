// Physically based atmosphere: Rayleigh + Mie scattering, ozone absorption, single
// scattering + an approximate multiple-scattering term. Earth values at 1:1 scale
// (the relief is 1:1 too, so mountains reach into thinner air as on Earth): the sky
// is blue at the ground, fades to black around 30-50 km, and the planet shows a
// glowing limb and a coloured terminator from orbit.
//
// No look-up tables: optical depths along rays come from an analytic approximation of
// the Chapman function, the in-scattering integral is ray-marched with samples
// concentrated where the air is dense.
//
// The aerosols (Mie) are the haze that limits how far one sees: their amount and
// thickness come from the weather (src/haze.rs), per frame.
//
// Requires ATM_R (planet radius, m) to be defined before inclusion.
// Everything is in the planet frame (origin at the planet centre, metres).

const float PI = 3.14159265;
const float H_R = 8000.0;            // Rayleigh scale height (m)
#ifndef HAZE // passes without the frame uniforms define it themselves
#include "frame.glsl"
#define HAZE sh.haze
#endif
#define H_M HAZE.y                   // Mie (haze) scale height (m)
const float ATM_THICK = 80000.0;     // top of the atmosphere (m above sea level)
const vec3 BETA_R = vec3(5.802, 13.558, 33.1) * 1e-6;     // Rayleigh scattering = extinction
#define BETA_ME HAZE.x                                    // Mie extinction (sea level)
#define BETA_MS (0.9 * HAZE.x)                         // Mie scattering (albedo 0.9)
// Ozone absorption (25 km layer), folded into the Rayleigh density: same column
// (15 km of peak density vs 8 km for air), absorbs orange-red, keeps twilight skies blue.
const vec3 BETA_O = vec3(0.650, 1.881, 0.085) * 1e-6 * 1.875;
const float MIE_G = 0.78;
// Sun irradiance above the atmosphere, in the terrain's units (outgoing radiance =
// albedo * SUN * cos). Scattering integrals use the true irradiance, PI * SUN_SPACE.
const vec3 SUN_SPACE = vec3(1.0, 0.985, 0.96) * 2.4;
const float SUN_COS = 0.999989; // cos of the sun's angular radius (0.267°)
// Multiple scattering: isotropic re-emission of a fraction of the single-scattered
// light (Hillaire 2020 measures ~25-50 % extra in the blue at noon).
const float MS_K = 0.35;

vec2 raySphere(vec3 o, vec3 d, float r) {
    float b = dot(o, d);
    float c = dot(o, o) - r * r;
    float disc = b * b - c;
    if (disc < 0.0) return vec2(-1e30); // miss: both behind
    float s = sqrt(disc);
    return vec2(-b - s, -b + s);
}

// Air "length" (∫ density ds, density = 1 at sea level) along the half-line starting
// at radius r with direction cosine mu to the zenith. Chapman function approximation
// Ch(x, χ) ≈ c / ((c - 1) cos χ + 1), c = sqrt(π x / 2); downward rays reflect the
// tangent point (exact identity for the integral).
float chapman(float r, float mu, float H) {
    float c = sqrt(0.5 * PI * r / H);
    float up = H * exp((ATM_R - r) / H);
    if (mu >= 0.0) return up * c / ((c - 1.0) * mu + 1.0);
    float rp = r * sqrt(max(1.0 - mu * mu, 0.0)); // radius at the tangent point
    float cp = sqrt(0.5 * PI * rp / H);
    return 2.0 * H * exp((ATM_R - rp) / H) * cp - up * c / ((c - 1.0) * (-mu) + 1.0);
}
vec2 airLen(vec3 p, vec3 d) {
    float r = length(p);
    float mu = dot(p, d) / r;
    return vec2(chapman(r, mu, H_R), chapman(r, mu, H_M));
}
vec3 extinction(vec2 len) {
    return (BETA_R + BETA_O) * len.x + BETA_ME * len.y;
}

// Transmittance from p toward the sun; 0 in the planet's shadow (soft over the disc).
vec3 sunTransmittance(vec3 p, vec3 l) {
    float r = length(p);
    float mu = dot(p, l) / r;
    float muH = -sqrt(max(1.0 - ATM_R * ATM_R / (r * r), 0.0)); // geometric horizon
    float lit = smoothstep(muH - 0.006, muH + 0.006, mu);
    if (lit <= 0.0) return vec3(0.0);
    return lit * exp(-extinction(airLen(p, l)));
}

// Transmittance along the segment a -> b, integrated from the endpoint that looks
// "most upward" (keeps the Chapman terms small, no cancellation).
vec3 segTransmittance(vec3 a, vec3 b) {
    vec3 d = b - a;
    float len = length(d);
    if (len < 1e-3) return vec3(1.0);
    d /= len;
    float muA = dot(a, d) / length(a), muB = -dot(b, d) / length(b);
    vec2 air = muA >= muB ? airLen(a, d) - airLen(b, d) : airLen(b, -d) - airLen(a, -d);
    return exp(-extinction(max(air, vec2(0.0))));
}

float phaseRayleigh(float mu) {
    return 3.0 / (16.0 * PI) * (1.0 + mu * mu);
}
float phaseMie(float mu) { // Cornette-Shanks
    const float g = MIE_G, g2 = g * g;
    return 3.0 / (8.0 * PI) * (1.0 - g2) * (1.0 + mu * mu) /
           ((2.0 + g2) * pow(max(1.0 + g2 - 2.0 * g * mu, 1e-4), 1.5));
}

float ign(vec2 px) { // interleaved gradient noise: march jitter, dithering
    return fract(52.9829189 * fract(dot(px, vec2(0.06711056, 0.00583715))));
}

// Light scattered toward the camera along c + v t, t in [0, tMax], and the
// transmittance of that segment. n: number of samples, jitter in [0, 1).
void atmosphere(vec3 c, vec3 v, float tMax, vec3 l, int n, float jitter, out vec3 inscatter, out vec3 transmit) {
    inscatter = vec3(0.0);
    transmit = vec3(1.0);
    vec2 ts = raySphere(c, v, ATM_R + ATM_THICK);
    float t0 = max(ts.x, 0.0), t1 = min(ts.y, tMax);
    if (t1 <= t0) return;
    vec3 a = c + v * t0;
    // Densest point of the segment: samples are packed quadratically toward it.
    float tLow = clamp(-dot(c, v), t0, t1);
    int nA = tLow <= t0 ? 0 : tLow >= t1 ? n : max(n / 2, 1); // samples before tLow
    int nB = n - nA;
    vec3 sumR = vec3(0.0), sumM = vec3(0.0), msR = vec3(0.0), msM = vec3(0.0);
    for (int i = 0; i < n; i++) {
        bool before = i < nA;
        float u = (float(before ? i : i - nA) + jitter) / float(before ? nA : nB);
        // before: t = tLow - (tLow - t0)(1-u)^2 ; after: t = tLow + (t1 - tLow) u^2
        float span = before ? tLow - t0 : t1 - tLow;
        float w = before ? 1.0 - u : u;
        float t = before ? tLow - span * w * w : tLow + span * w * w;
        float dt = 2.0 * span * w / float(before ? nA : nB);
        vec3 p = c + v * t;
        float h = length(p) - ATM_R;
        float rhoR = exp(-h / H_R), rhoM = exp(-h / H_M);
        vec3 tv = segTransmittance(a, p) * dt;
        vec3 tr = tv * sunTransmittance(p, l);
        sumR += rhoR * tr;
        sumM += rhoM * tr;
        // Multiply scattered light reaches into the planet's shadow (twilight wedge):
        // softer shadow, air above the point as the filter.
        float r = length(p), muS = dot(p, l) / r;
        float muH = -sqrt(max(1.0 - ATM_R * ATM_R / (r * r), 0.0));
        float soft = smoothstep(muH - 0.25, muH + 0.15, muS);
        vec3 tm = tv * soft * exp(-extinction(airLen(p, normalize(p + l * r))));
        msR += rhoR * tm;
        msM += rhoM * tm;
    }
    float mu = dot(v, l);
    vec3 single = BETA_R * sumR * phaseRayleigh(mu) + BETA_MS * sumM * phaseMie(mu);
    vec3 multi = (BETA_R * msR + BETA_MS * msM) * (MS_K / (4.0 * PI));
    inscatter = PI * SUN_SPACE * (single + multi);
    transmit = segTransmittance(a, c + v * t1);
}

// Sky radiance seen from p along v (ray stops at the sea-level sphere).
vec3 skyRadiance(vec3 p, vec3 v, vec3 l, int n, float jitter) {
    vec2 g = raySphere(p, v, ATM_R);
    float tMax = g.x > 0.0 ? g.x : 1e30;
    vec3 ins, tr;
    atmosphere(p, v, tMax, l, n, jitter, ins, tr);
    return ins;
}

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
// One parameter set per planet (Atmo): Earth as above, its aerosols (Mie) being the
// haze that limits how far one sees: their amount and thickness come from the
// weather (src/haze.rs), per frame. Mars a thin CO2 atmosphere (~2.6 % of Earth's gas
// scattering) loaded with dust that scatters red more than blue (butterscotch sky,
// bright forward halo around the sun), kept in the lowest ~6 km (scale height) as
// outside dust storms.
// Positions passed to these functions are in the planet's own frame (origin at its
// centre, metres); `Atmo.center` moves world (= Earth frame) positions there.
// Requires common.glsl (MARS_CENTER).

const float PI = 3.14159265;
const float PLANET_R = 63710.0;
#ifndef HAZE // passes without the frame uniforms define it themselves
#include "frame.glsl"
#define HAZE frame.haze // x: aerosol extinction at sea level (1/m), y: its scale height (m)
#endif
const vec3 BETA_R = vec3(5.802, 13.558, 33.1) * 1e-6;     // Earth Rayleigh scattering = extinction
// Ozone absorption (25 km layer), folded into the Rayleigh density: same column
// (15 km of peak density vs 8 km for air), absorbs orange-red, keeps twilight skies blue.
const vec3 BETA_O = vec3(0.650, 1.881, 0.085) * 1e-6 * 1.875;

struct Atmo {
    vec3 center; // world position of the planet's centre
    float R;     // reference (sea level) radius
    float top;   // thickness of the atmosphere (m)
    float hR;    // gas scale height (m)
    float hM;    // aerosol scale height (m)
    vec3 bR;     // gas scattering (= extinction)
    vec3 bO;     // extra gas absorption (ozone), with the gas density
    vec3 bMS;    // aerosol scattering
    vec3 bME;    // aerosol extinction
    float g;     // aerosol phase asymmetry
    float msk;   // multiple scattering: re-emitted fraction
};
// Earth's haze: Mie extinction and scale height from the weather, scattering albedo 0.9.
#define EARTH_ATMO Atmo(vec3(0.0), PLANET_R, 80000.0, 8000.0, HAZE.y, BETA_R, BETA_O, \
                        vec3(0.9 * HAZE.x), vec3(HAZE.x), 0.78, 0.35)
const Atmo MARS_ATMO = Atmo(MARS_CENTER, PLANET_R, 45000.0, 11100.0, 6000.0, BETA_R * 0.026, vec3(0.0),
                            vec3(4.6, 3.6, 2.4) * 1e-5, vec3(5.0, 4.8, 4.6) * 1e-5, 0.70, 0.50);
Atmo atmoOf(int planet) {
    return planet == MARS ? MARS_ATMO : EARTH_ATMO;
}
// Sun irradiance above the atmosphere, in the terrain's units (outgoing radiance =
// albedo * SUN * cos). Scattering integrals use the true irradiance, PI * SUN_SPACE.
const vec3 SUN_SPACE = vec3(1.0, 0.985, 0.96) * 2.4;
const float SUN_COS = 0.999989; // cos of the sun's angular radius (0.267°)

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
float chapman(float R, float r, float mu, float H) {
    float c = sqrt(0.5 * PI * r / H);
    float up = H * exp((R - r) / H);
    if (mu >= 0.0) return up * c / ((c - 1.0) * mu + 1.0);
    float rp = r * sqrt(max(1.0 - mu * mu, 0.0)); // radius at the tangent point
    float cp = sqrt(0.5 * PI * rp / H);
    return 2.0 * H * exp((R - rp) / H) * cp - up * c / ((c - 1.0) * (-mu) + 1.0);
}
vec2 airLen(Atmo a, vec3 p, vec3 d) {
    float r = length(p);
    float mu = dot(p, d) / r;
    return vec2(chapman(a.R, r, mu, a.hR), chapman(a.R, r, mu, a.hM));
}
vec3 extinction(Atmo a, vec2 len) {
    return (a.bR + a.bO) * len.x + a.bME * len.y;
}

// Transmittance from p toward the sun; 0 in the planet's shadow (soft over the disc).
vec3 sunTransmittance(Atmo a, vec3 p, vec3 l) {
    float r = length(p);
    float mu = dot(p, l) / r;
    float muH = -sqrt(max(1.0 - a.R * a.R / (r * r), 0.0)); // geometric horizon
    float lit = smoothstep(muH - 0.006, muH + 0.006, mu);
    if (lit <= 0.0) return vec3(0.0);
    return lit * exp(-extinction(a, airLen(a, p, l)));
}

// Transmittance along the segment a -> b, integrated from the endpoint that looks
// "most upward" (keeps the Chapman terms small, no cancellation).
vec3 segTransmittance(Atmo at, vec3 a, vec3 b) {
    vec3 d = b - a;
    float len = length(d);
    if (len < 1e-3) return vec3(1.0);
    d /= len;
    float muA = dot(a, d) / length(a), muB = -dot(b, d) / length(b);
    vec2 air = muA >= muB ? airLen(at, a, d) - airLen(at, b, d) : airLen(at, b, -d) - airLen(at, a, -d);
    return exp(-extinction(at, max(air, vec2(0.0))));
}

float phaseRayleigh(float mu) {
    return 3.0 / (16.0 * PI) * (1.0 + mu * mu);
}
float phaseMie(float mu, float g) { // Cornette-Shanks
    float g2 = g * g;
    return 3.0 / (8.0 * PI) * (1.0 - g2) * (1.0 + mu * mu) /
           ((2.0 + g2) * pow(max(1.0 + g2 - 2.0 * g * mu, 1e-4), 1.5));
}

float ign(vec2 px) { // interleaved gradient noise: march jitter, dithering
    return fract(52.9829189 * fract(dot(px, vec2(0.06711056, 0.00583715))));
}

// Light scattered toward the camera along c + v t, t in [0, tMax], and the
// transmittance of that segment. n: number of samples, jitter in [0, 1).
// Same over the part [tMin, tMax] of the ray only.
void atmosphereRange(Atmo at, vec3 c, vec3 v, float tMin, float tMax, vec3 l, int n, float jitter, out vec3 inscatter, out vec3 transmit) {
    inscatter = vec3(0.0);
    transmit = vec3(1.0);
    vec2 ts = raySphere(c, v, at.R + at.top);
    float t0 = max(ts.x, tMin), t1 = min(ts.y, tMax);
    if (t1 <= t0) return;
    vec3 a = c + v * t0;
    // Densest point of the segment: samples are packed quadratically toward it.
    float tLow = clamp(-dot(c, v), t0, t1);
    int nA = tLow <= t0 ? 0 : tLow >= t1 ? n : max(n / 2, 1); // samples before tLow
    int nB = n - nA;
    vec3 sumR = vec3(0.0), sumM = vec3(0.0), msR = vec3(0.0), msM = vec3(0.0);
    vec3 od = vec3(0.0); // optical depth from a, accumulated along the samples (t ascending)
    for (int i = 0; i < n; i++) {
        bool before = i < nA;
        float u = (float(before ? i : i - nA) + jitter) / float(before ? nA : nB);
        // before: t = tLow - (tLow - t0)(1-u)^2 ; after: t = tLow + (t1 - tLow) u^2
        float span = before ? tLow - t0 : t1 - tLow;
        float w = before ? 1.0 - u : u;
        float t = before ? tLow - span * w * w : tLow + span * w * w;
        float dt = 2.0 * span * w / float(before ? nA : nB);
        vec3 p = c + v * t;
        float h = length(p) - at.R;
        float rhoR = exp(-h / at.hR), rhoM = exp(-h / at.hM);
        vec3 sigma = (at.bR + at.bO) * rhoR + at.bME * rhoM;
        vec3 tv = exp(-(od + 0.5 * sigma * dt)) * dt;
        od += sigma * dt;
        vec3 tr = tv * sunTransmittance(at, p, l);
        sumR += rhoR * tr;
        sumM += rhoM * tr;
        // Multiply scattered light reaches into the planet's shadow (twilight wedge):
        // softer shadow, air above the point as the filter.
        float r = length(p), muS = dot(p, l) / r;
        float muH = -sqrt(max(1.0 - at.R * at.R / (r * r), 0.0));
        float soft = smoothstep(muH - 0.25, muH + 0.15, muS);
        vec3 tm = tv * soft * exp(-extinction(at, airLen(at, p, normalize(p + l * r))));
        msR += rhoR * tm;
        msM += rhoM * tm;
    }
    float mu = dot(v, l);
    vec3 single = at.bR * sumR * phaseRayleigh(mu) + at.bMS * sumM * phaseMie(mu, at.g);
    vec3 multi = (at.bR * msR + at.bMS * msM) * (at.msk / (4.0 * PI));
    inscatter = PI * SUN_SPACE * (single + multi);
    transmit = segTransmittance(at, a, c + v * t1);
}
void atmosphere(Atmo at, vec3 c, vec3 v, float tMax, vec3 l, int n, float jitter, out vec3 inscatter, out vec3 transmit) {
    atmosphereRange(at, c, v, 0.0, tMax, l, n, jitter, inscatter, transmit);
}

// Sky radiance seen from p (planet frame) along v (ray stops at the sea-level sphere).
vec3 skyRadiance(Atmo at, vec3 p, vec3 v, vec3 l, int n, float jitter) {
    vec2 g = raySphere(p, v, at.R);
    float tMax = g.x > 0.0 ? g.x : 1e30;
    vec3 ins, tr;
    atmosphere(at, p, v, tMax, l, n, jitter, ins, tr);
    return ins;
}

// Sunlight reaching a point of planet `planet` (world position), filtered by its air.
vec3 sunAt(int planet, vec3 world, vec3 l) {
    Atmo a = atmoOf(planet);
    return SUN_SPACE * sunTransmittance(a, world - a.center, l);
}

// Aerial perspective between the camera (world position cw) and a point of planet
// `planet` at camera-relative offset rel: the point's own atmosphere first, then the
// other planet's (the camera's, when looking from one planet to the other). A ray
// that misses an atmosphere costs one sphere test.
#ifdef AP_LUT
// With the aerial-perspective volume (ap.glsl, computed once per frame by ap.comp):
// the air from the camera up to the point is interpolated between the two slices
// around it (both planets' air). Only beyond the volume's last slice (far out in
// space) is the rest of the ray marched. Result: what lies at distance dist along v
// is seen as col * tr + ins. uv: screen position (0..1) of the ray.
void aerialParts(vec3 cw, vec3 v, float dist, int planet, vec3 l, float jitter, vec2 uv, out vec3 ins, out vec3 tr) {
    if (dist < AP_TMAX) {
        vec3 uvw = vec3(uv, (apSlice(dist) + 0.5) / float(AP_D));
        ins = texture(apIns, uvw).rgb;
        tr = texture(apTr, uvw).rgb;
        return;
    }
    float k = float(AP_D - 1);
    float tk = apDist(k);
    ins = vec3(0.0);
    tr = vec3(1.0);
    for (int i = 0; i < 2; i++) {
        Atmo a = atmoOf(i == 0 ? planet : 1 - planet);
        vec3 insS, trS;
        atmosphereRange(a, cw - a.center, v, tk, dist, l, AP_TAIL_SAMPLES, jitter, insS, trS);
        ins = ins * trS + insS;
        tr *= trS;
    }
    vec3 uvw = vec3(uv, (k + 0.5) / float(AP_D));
    vec3 trP = texture(apTr, uvw).rgb;
    ins = ins * trP + texture(apIns, uvw).rgb;
    tr *= trP;
}
#ifndef AP_COMPUTE // no gl_FragCoord in compute shaders: aerialParts with an explicit uv
vec3 aerial(vec3 col, vec3 cw, vec3 rel, int planet, vec3 l, float jitter) {
    float dist = length(rel);
    if (dist <= 30.0) return col;
    vec3 ins, tr;
    aerialParts(cw, rel / dist, dist, planet, l, jitter, gl_FragCoord.xy / AP_VIEWPORT, ins, tr);
    return col * tr + ins;
}
#endif
#else
vec3 aerial(vec3 col, vec3 cw, vec3 rel, int planet, vec3 l, float jitter) {
    float dist = length(rel);
    if (dist <= 30.0) return col;
    vec3 v = rel / dist;
    int n = int(clamp(dist / 2000.0, 4.0, 12.0));
    for (int k = 0; k < 2; k++) {
        Atmo a = atmoOf(k == 0 ? planet : 1 - planet);
        vec3 ins, tr;
        atmosphere(a, cw - a.center, v, dist, l, n, jitter, ins, tr);
        col = col * tr + ins;
    }
    return col;
}
#endif

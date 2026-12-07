// Volumetric clouds: density field, ray march and shadow (see clouds.frag for the
// model). Shared by the march (clouds_march.comp) and the composite (clouds.frag).
// Requires: push constants `pc` (CloudPush layout), common.glsl, atmosphere.glsl.

layout(set = 0, binding = 1) uniform sampler3D shapeTex;
layout(set = 0, binding = 2) uniform sampler3D detailTex;
layout(set = 0, binding = 3) uniform sampler3D weatherTex;

float R; // sea-level radius
vec3 L;  // sun direction

// Ray / sphere (centred on the planet): (near, far), near > far on a miss. Closest-
// approach form, precise in f32 at 64 km from the centre.
vec2 shellHit(vec3 ro, vec3 rd, float r) {
    float b = dot(ro, rd);
    vec3 q = ro - b * rd;
    float lq = length(q);
    float h = (r - lq) * (r + lq);
    if (h < 0.0) return vec2(1e9, -1e9);
    h = sqrt(h);
    return vec2(-b - h, -b + h);
}

const float CLOUD_BASE = 1500.0, CLOUD_TOP = 5000.0; // altitudes (m)
const float SIGMA = 0.10;               // extinction of the densest cloud (1/m)
const vec3 WIND = vec3(11.0, 1.5, 5.0); // m/s, planet frame
const float SHAPE_PERIOD = 7000.0;      // m: one tile of each noise volume
const float DETAIL_PERIOD = 600.0;
const float WEATHER_PERIOD = 70000.0;

float remap(float x, float a, float b, float c, float d) {
    return c + (x - a) / (b - a) * (d - c);
}
float hg(float mu, float g) {
    float g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * mu, 1e-4), 1.5));
}

// Weather at p: x = coverage, y = cloud type (0 stratus, 1 cumulus), z = darkening.
vec3 weather(vec3 p) {
    vec3 w = textureLod(weatherTex, (p - WIND * pc.camPos.w * 0.3) / WEATHER_PERIOD, 0.0).rgb;
    // A second, rotated lookup breaks the repetition of the tile around the planet.
    vec3 w2 = textureLod(weatherTex, (p.zxy * 0.71 + 13000.0) / (WEATHER_PERIOD * 1.7), 0.0).rgb;
    float cov = clamp(remap(w.r * 0.6 + w2.r * 0.4, 0.3, 0.75, 0.0, 1.0) + pc.sun.w, 0.0, 1.0);
    return vec3(cov, clamp(w.g * 0.7 + w2.g * 0.3, 0.0, 1.0), w.b);
}

// Vertical profile in [0, 1] for height fraction h in the layer, per cloud type.
float heightProfile(float h, float type) {
    float top = mix(0.22, 1.0, type);
    float bottom = mix(0.0, 0.05, type);
    return smoothstep(bottom, bottom + 0.06, h) * (1.0 - smoothstep(top * 0.45, top, h));
}

// Cloud density (0 … ~1). fp: sample footprint (m), picks the noise mips; detail:
// erosion pass; dist: distance to the camera.
float cloudDensity(vec3 p, float h, float fp, bool detail, float dist) {
    if (h <= 0.0 || h >= 1.0) return 0.0;
    vec3 w = weather(p);
    float prof = heightProfile(h, w.y);
    if (w.x <= 0.0 || prof <= 0.0) return 0.0;
    // Wind: the whole field drifts, the tops lean downwind.
    vec3 q = p - WIND * (pc.camPos.w + h * 120.0);
    vec4 n = textureLod(shapeTex, q / SHAPE_PERIOD, max(log2(fp / (SHAPE_PERIOD / 128.0)) - 0.5, 0.0));
    float fbm = dot(n.gba, vec3(0.625, 0.25, 0.125));
    float base = remap(n.r, fbm - 1.0, 1.0, 0.0, 1.0) * prof;
    float d = clamp(remap(base, 1.0 - w.x, 1.0, 0.0, 1.0), 0.0, 1.0) * w.x;
    if (d <= 0.0 || !detail) return d;
    vec3 dn = textureLod(detailTex, q / DETAIL_PERIOD + vec3(0.0, pc.camPos.w * 0.004, 0.0),
                         max(log2(fp / (DETAIL_PERIOD / 64.0)) - 0.5, 0.0)).rgb;
    float dfbm = dot(dn, vec3(0.625, 0.25, 0.125));
    // Up close, a finer octave keeps the edges crisp (fades out with distance).
    float fine = 1.0 - smoothstep(2000.0, 6000.0, dist);
    if (fine > 0.0) {
        vec3 dn2 = textureLod(detailTex, q / (DETAIL_PERIOD * 0.23) + vec3(0.37, 0.11, 0.73), 0.0).rgb;
        dfbm = mix(dfbm, dfbm * 0.7 + dot(dn2, vec3(0.625, 0.25, 0.125)) * 0.3, fine);
    }
    // Wispy, torn bases; billowy, cauliflower tops.
    float m = mix(1.0 - dfbm, dfbm, clamp(h * 6.0, 0.0, 1.0));
    d = clamp(remap(d, m * 0.4, 1.0, 0.0, 1.0), 0.0, 1.0);
    // Sharp edges: a cloud's boundary is a thin transition, not a long fade (the
    // threshold drops the faint specks the erosion leaves behind).
    d = clamp((d - 0.015) * 1.8, 0.0, 1.0);
    // More water higher up in the cloud: darker bases from below, bright crisp tops.
    return d * mix(0.55, 1.15, h) * mix(1.0, 1.6, w.z * w.y);
}

float layerH(vec3 p) {
    return (length(p) - R - CLOUD_BASE) / (CLOUD_TOP - CLOUD_BASE);
}

// Optical depth (density × m) toward the sun from p: growing steps (~4 km in all),
// detail on the first ones only.
float lightMarch(vec3 p) {
    float od = 0.0, t = 0.0, ds = 45.0;
    for (int i = 0; i < 7; i++) {
        vec3 s = p + L * (t + ds * 0.5);
        od += cloudDensity(s, layerH(s), ds, i < 3, 1e9) * ds;
        t += ds;
        ds *= 1.9;
    }
    return od;
}

// Multiple scattering octaves: each one less extinct, more isotropic, dimmer.
float cloudScatter(float od, float mu) {
    float s = 0.0, a = 1.0, b = 1.0, c = 1.0;
    for (int i = 0; i < 4; i++) {
        float ph = mix(hg(mu, 0.8 * c), hg(mu, -0.25 * c), 0.3);
        s += a * exp(-SIGMA * od * b) * ph;
        a *= 0.5;
        b *= 0.5;
        c *= 0.5;
    }
    return s;
}

// Segment of the ray inside the cloud layer (only the first one).
vec2 cloudSegment(vec3 ro, vec3 rd) {
    float rb = R + CLOUD_BASE, rt = R + CLOUD_TOP;
    float r0 = length(ro);
    vec2 to = shellHit(ro, rd, rt), ti = shellHit(ro, rd, rb);
    bool hitInner = ti.x < ti.y && ti.x > 0.0;
    if (r0 > rt) {
        if (to.x > to.y || to.y < 0.0) return vec2(1.0, 0.0);
        return vec2(to.x, hitInner ? ti.x : to.y);
    }
    if (r0 > rb) return vec2(0.0, hitInner ? ti.x : to.y);
    return vec2(ti.y, to.y);
}

// Returns (radiance, transmittance); tAvg = opacity-weighted distance of the clouds.
vec4 marchClouds(vec3 ro, vec3 rd, float tEnd, float jitter, out float tAvg) {
    tAvg = 0.0;
    vec2 seg = cloudSegment(ro, rd);
    float t0 = seg.x, t1 = min(min(seg.y, tEnd), seg.x + 90000.0);
    if (t1 <= t0) return vec4(0.0, 0.0, 0.0, 1.0);

    float mu = dot(rd, L);
    vec3 entry = ro + rd * t0;
    vec3 up = normalize(entry);
    vec3 sunE = PI * SUN_SPACE * sunTransmittance(EARTH_ATMO, entry + up * 1500.0, L);
    // Ambient: sky light from above (zenith radiance, a bit more for the brighter
    // horizon) and light bounced off the ground from below.
    vec3 sky = skyRadiance(EARTH_ATMO, entry, up, L, 12, 0.5) * 1.2;
    vec3 ground = sunE * max(dot(up, L), 0.0) * 0.25 / PI;

    float T = 1.0, wsum = 0.0;
    vec3 Lc = vec3(0.0);
    float ds0 = clamp((t1 - t0) / 48.0, 30.0, 400.0);
    float t = t0 + jitter * clamp(t0 * 0.005, 12.0, ds0);
    int empty = 0;
    for (int i = 0; i < 400 && t < t1; i++) {
        float ds = clamp(t * 0.005, 12.0, ds0);
        // Big strides through clear air, fine ones inside the cloud.
        if (empty > 4) ds *= 2.5;
        vec3 p = ro + rd * t;
        float h = layerH(p);
        float d = cloudDensity(p, h, ds, true, t);
        if (d > 0.002) {
            if (empty > 4) {
                // Stepped over the edge: back up to the start of this stride.
                t -= ds * 0.6;
                empty = 0;
                continue;
            }
            float od = lightMarch(p);
            // Ambient is occluded by the cloud itself: less inside dense parts and low down.
            float occl = exp(-d * 1.2) * mix(0.35, 1.0, h);
            vec3 S = sunE * cloudScatter(od, mu) + mix(ground, sky, smoothstep(0.0, 1.0, h)) * occl;
            float e = exp(-d * SIGMA * ds);
            Lc += T * S * (1.0 - e); // σs = σt: water clouds barely absorb
            wsum += T * (1.0 - e);
            tAvg += t * T * (1.0 - e);
            T *= e;
            if (T < 0.005) break;
        } else {
            empty++;
        }
        t += ds;
    }
    tAvg = wsum > 0.0 ? tAvg / wsum : t0;
    // Fade out the farthest clouds rather than cut them at the march's end.
    float fade = 1.0 - smoothstep(60000.0, 90000.0, tAvg - t0);
    return vec4(Lc * fade, mix(1.0, T, fade));
}

// Transmittance of the cloud layer from a ground point toward the sun.
float cloudShadow(vec3 p) {
    vec2 seg = cloudSegment(p, L);
    float t0 = seg.x, t1 = min(seg.y, seg.x + 20000.0);
    if (t1 <= t0) return 1.0;
    const int N = 12;
    float ds = (t1 - t0) / float(N), od = 0.0;
    for (int i = 0; i < N; i++) {
        vec3 s = p + L * (t0 + (float(i) + 0.5) * ds);
        od += cloudDensity(s, layerH(s), ds, i < 6, 1e9) * ds;
    }
    return exp(-SIGMA * od);
}


// Shared by the terrain fragment and tessellation-evaluation shaders: material
// constants, desert field and the material rules.

const int GRASS = 0, SAND = 1, ROCK = 2, SNOW = 3;
const float VOXEL_M = 0.25;
// Real-world texture size, in voxels (25 cm): 1.5 m, 2 m, 2.5 m, 2 m.
const int PERIOD[4] = int[](6, 8, 10, 8);
// Real relief carried by each height map (m): displacement amplitude.
const float DISP[4] = float[](0.04, 0.06, 0.25, 0.06);
const vec3 POLE = vec3(0.0, 1.0, 0.0);

float hash13(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.zyx + 31.32);
    return fract((p.x + p.y) * p.z);
}
float vnoise(vec3 p) {
    vec3 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(hash13(i), hash13(i + vec3(1, 0, 0)), f.x),
                   mix(hash13(i + vec3(0, 1, 0)), hash13(i + vec3(1, 1, 0)), f.x), f.y),
               mix(mix(hash13(i + vec3(0, 0, 1)), hash13(i + vec3(1, 0, 1)), f.x),
                   mix(hash13(i + vec3(0, 1, 1)), hash13(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}
// Desert zones: low-frequency field on the unit sphere (features of ~20 km).
// Mirrored on the CPU in camera.rs (aridity) to place the camera presets.
float aridity(vec3 up) {
    vec3 p = up * 3.0 + vec3(17.0, -4.0, 9.0);
    return (0.5 * vnoise(p) + 0.25 * vnoise(p * 2.03) + 0.125 * vnoise(p * 4.01)) / 0.875;
}

// Forest density in [0, 1] (patches of a few km). Mirrored in src/fields.rs (`forest`).
float forest(vec3 up) {
    vec3 p = up * 12.0 + vec3(3.1, 7.7, -2.3);
    float f = (0.5 * vnoise(p) + 0.25 * vnoise(p * 2.03) + 0.125 * vnoise(p * 4.01) + 0.0625 * vnoise(p * 8.05)) / 0.9375;
    return smoothstep(0.52, 0.62, f);
}

// Material weights (grass, sand, rock, snow), continuous everywhere: no per-voxel
// choice. Inputs: x = altitude above sea (m), y = landform slope at 32 m scale
// (degrees), z = |sin latitude|, w = aridity. Only landscape-scale inputs: a single
// steep voxel never turns into a rock dot. n in [-1, 1] wobbles the boundaries.
vec4 materialWeights(vec4 t, float n) {
    float rock = smoothstep(11.0, 17.0, t.y + 3.0 * n);
    float snow = smoothstep(0.80, 0.86, t.z + t.x * 2e-5 + 0.015 * n);
    float sand = max(1.0 - smoothstep(2.0, 6.0, t.x + 1.5 * n), smoothstep(0.60, 0.66, t.w + 0.015 * n));
    float r = 1.0 - rock;
    return vec4(r * (1.0 - snow) * (1.0 - sand), r * (1.0 - snow) * sand, rock, r * snow);
}
// Boundary noise (~[-1, 1]), features of ~1.5 m and ~6 m. p: planet-frame position (m).
float boundaryNoise(vec3 p) {
    return (0.65 * vnoise(p * (1.0 / 6.0)) + 0.35 * vnoise(p * (1.0 / 1.5) + 7.3)) * 2.0 - 1.0;
}
// Height-based blend: in a transition the material whose height map is higher there
// wins (sand fills the gaps between stones, grass tufts poke through sand), instead
// of a flat cross-fade. Continuous in w: a material with w = 0 gets no weight.
vec4 heightBlend(vec4 w, vec4 h) {
    vec4 a = w + 0.6 * h * clamp(w * 8.0, 0.0, 1.0);
    float ma = max(max(a.x, a.y), max(a.z, a.w)) - 0.12;
    vec4 b = max(a - ma, 0.0);
    return b / max(b.x + b.y + b.z + b.w, 1e-4);
}

// Texture coordinates: wrap on the exact integer origin so they stay small (f32-exact).
vec2 matUV(int m, ivec2 origin, vec2 g) {
    return (vec2(origin % PERIOD[m]) + g) / float(PERIOD[m]);
}

vec3 aces(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

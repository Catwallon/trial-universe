// Shared by the terrain fragment and tessellation-evaluation shaders: material
// constants, desert field and the per-voxel material rules.

const int GRASS = 0, SAND = 1, ROCK = 2, SNOW = 3;
const float VOXEL_M = 0.25;
// Real-world texture size, in voxels (25 cm): 1.5 m, 2 m, 2.5 m, 2 m.
const int PERIOD[4] = int[](6, 8, 10, 8);
// Real relief carried by each height map (m): displacement amplitude.
const float DISP[4] = float[](0.04, 0.06, 0.25, 0.06);
const vec3 POLE = vec3(0.0, 1.0, 0.0);

uvec3 pcg3d(uvec3 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}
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

// Inputs: x = altitude above sea (m), y = landform slope at 32 m scale (degrees),
// z = |sin latitude|, w = aridity; cliff = local slope (1 - cos) of the surface.
int classify(vec4 t, float cliff, float j) {
    if (t.y > 14.0 + 1.5 * j || cliff > 0.21 + 0.03 * j) return ROCK; // steep ground, cliffs
    if (t.z + t.x * 2e-5 > 0.83 + 0.02 * j) return SNOW;            // polar caps
    if (t.x < 4.0 + 1.5 * j || t.w > 0.63 + 0.02 * j) return SAND;  // shores, sea floor, deserts
    return GRASS;
}
vec4 smoothWeights(vec4 t, float cliff) {
    float rock = max(smoothstep(12.0, 16.0, t.y), smoothstep(0.17, 0.26, cliff));
    float snow = smoothstep(0.80, 0.86, t.z + t.x * 2e-5);
    float sand = max(1.0 - smoothstep(2.0, 6.0, t.x), smoothstep(0.60, 0.66, t.w));
    float r = 1.0 - rock;
    return vec4(r * (1.0 - snow) * (1.0 - sand), r * (1.0 - snow) * sand, rock, r * snow);
}

// Texture coordinates: wrap on the exact integer origin so they stay small (f32-exact).
vec2 matUV(int m, ivec2 origin, vec2 g) {
    return (vec2(origin % PERIOD[m]) + g) / float(PERIOD[m]);
}

#version 460
#extension GL_GOOGLE_include_directive : require
// Shared by the terrain and water pipelines (specialization constant WATER).

layout(constant_id = 0) const bool WATER = false;

layout(location = 0) in vec3 inPos;      // relative to tile origin
layout(location = 1) in vec2 inNormalOct; // snorm16x2 octahedral
layout(location = 2) in vec4 inMaterial;  // x: landform slope / 90°

struct Tile {
    vec4 offsetStep;      // xyz: tile origin - camera, w: voxels per quad
    ivec4 originFaceBase; // xy: absolute voxel origin, z: face, w: base vertex
    vec4 limit;           // xy: face end relative to origin
    vec4 upAlt;           // xyz: unit direction of the tile origin, w: its altitude (m)
};
layout(std430, set = 0, binding = 0) readonly buffer Tiles { Tile tiles[]; };

layout(push_constant) uniform PC {
    mat4 viewProj; // rotation-only view (camera at origin) * reversed-Z infinite proj
    vec4 sunDir;   // w: time (s)
    vec4 target;   // xyz: picked corner relative to camera, w: highlight radius
    vec4 params;   // xy: viewport size, w: sea level (m)
    vec4 camPos;   // xyz: camera in planet frame, w: planet radius
} pc;

layout(location = 0) out vec3 vRel;
layout(location = 1) out vec3 vNormal;
layout(location = 2) out vec2 vGrid;
layout(location = 3) flat out ivec3 vOriginFace;
layout(location = 4) out float vAlt; // terrain altitude (m); under water: depth = sea - vAlt
layout(location = 5) out vec3 vUp;
layout(location = 6) out float vSlope; // landform slope (degrees)
layout(location = 7) out float vSkirt; // 1 on skirt bottoms (crack fillers)
layout(location = 8) out float vArid;  // desert field (varies over ~20 km: per vertex is plenty)

#include "common.glsl"

const int GRID_V = 33;
const int GRID_VERTS = GRID_V * GRID_V;

vec3 octDecode(vec2 e) {
    vec3 v = vec3(e, 1.0 - abs(e.x) - abs(e.y));
    float t = max(-v.z, 0.0);
    v.x += v.x >= 0.0 ? -t : t;
    v.y += v.y >= 0.0 ? -t : t;
    return normalize(v);
}

// Same depth bit for bit in the depth prepass and the shading pass (depth EQUAL).
invariant gl_Position;

void main() {
    Tile t = tiles[gl_InstanceIndex];
    int local = gl_VertexIndex - t.originFaceBase.w;
    ivec2 ij;
    if (local < GRID_VERTS) {
        ij = ivec2(local % GRID_V, local / GRID_V);
    } else {
        int s = local - GRID_VERTS;
        int e = s / GRID_V;
        int k = s % GRID_V;
        ij = e == 0 ? ivec2(k, 0) : e == 1 ? ivec2(k, 32) : e == 2 ? ivec2(0, k) : ivec2(32, k);
    }
    // Lattice coordinates in voxels, derived from the vertex index (not stored).
    vGrid = min(vec2(ij) * t.offsetStep.w, t.limit.xy);

    // Altitude relative to the tile origin, to 2nd order: |C + p| - R with C the tile
    // origin, without ever forming planet-scale f32 coordinates (mm-exact).
    vec3 n = t.upAlt.xyz;
    float rc = pc.camPos.w + t.upAlt.w;
    float np = dot(n, inPos);
    float alt = t.upAlt.w + np + (dot(inPos, inPos) - np * np) / (2.0 * rc);
    vec3 up = normalize(n * rc + inPos);
    // The series is mm-exact near the tile origin but drifts kilometres away from it
    // (skirts of huge distant tiles): there f32 on the full radius is plenty.
    if (dot(inPos, inPos) > 1e6) alt = length(n * rc + inPos) - pc.camPos.w;

    vec3 rel = inPos + t.offsetStep.xyz;
    vSkirt = local < GRID_VERTS ? 0.0 : 1.0;
    vSlope = WATER ? 0.0 : inMaterial.x * 90.0;
    if (WATER) {
        // Same tile, projected onto the flat sea surface; where the ground is higher
        // the water ends up below it and the depth test hides it. Skirts hang a little
        // below it to hide cracks between tiles of different LOD, seen from above only:
        // from under the sea they would be curtains, so they fold flat onto the surface.
        bool camUnder = length(pc.camPos.xyz) - pc.camPos.w < pc.params.w;
        rel += up * (pc.params.w - alt - (camUnder ? 0.0 : 0.6 * vSkirt));
    }
    vRel = rel;
    vNormal = octDecode(inNormalOct);
    vOriginFace = t.originFaceBase.xyz;
    vAlt = alt;
    vUp = up;
    int planet = planetOf(t.originFaceBase.z);
    vArid = WATER ? 0.0 : planet == MARS ? marsDust(up) : aridity(up);
    gl_Position = pc.viewProj * vec4(rel, 1.0);
}

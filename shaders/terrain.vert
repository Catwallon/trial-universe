#version 460

layout(location = 0) in vec3 inPos;      // relative to tile origin
layout(location = 1) in vec2 inNormalOct; // snorm16x2 octahedral

struct Tile {
    vec4 offsetStep;      // xyz: tile origin - camera, w: voxels per quad
    ivec4 originFaceBase; // xy: absolute voxel origin, z: face, w: base vertex
    vec4 limit;           // xy: face end relative to origin
};
layout(std430, set = 0, binding = 0) readonly buffer Tiles { Tile tiles[]; };

layout(push_constant) uniform PC {
    mat4 viewProj; // rotation-only view (camera at origin) * reversed-Z infinite proj
    vec4 sunDir;
    vec4 target;   // xyz: picked corner relative to camera, w: highlight radius
    vec4 params;   // xy: viewport size, z: grid on/off, w: voxel size (m)
    vec4 camPos;   // xyz: camera in planet frame (f32: colouring only), w: radius
} pc;

layout(location = 0) out vec3 vRel;
layout(location = 1) out vec3 vNormal;
layout(location = 2) out vec2 vGrid;
layout(location = 3) flat out ivec3 vOriginFace;
layout(location = 4) out float vAlt;
layout(location = 5) out vec3 vUp;

const int GRID_V = 33;
const int GRID_VERTS = GRID_V * GRID_V;

vec3 octDecode(vec2 e) {
    vec3 v = vec3(e, 1.0 - abs(e.x) - abs(e.y));
    float t = max(-v.z, 0.0);
    v.x += v.x >= 0.0 ? -t : t;
    v.y += v.y >= 0.0 ? -t : t;
    return normalize(v);
}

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
    vec3 rel = inPos + t.offsetStep.xyz;
    vRel = rel;
    vNormal = octDecode(inNormalOct);
    vOriginFace = t.originFaceBase.xyz;
    vec3 world = rel + pc.camPos.xyz;
    vAlt = length(world) - pc.camPos.w;
    vUp = normalize(world);
    gl_Position = pc.viewProj * vec4(rel, 1.0);
}

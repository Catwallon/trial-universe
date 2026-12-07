#version 460
#extension GL_GOOGLE_include_directive : require
// Voxel structures (src/structure.rs, src/city.rs): one mesh per level of detail, its
// voxel corners pulled onto the shape, drawn instanced; each instance is an anchor
// relative to the camera and a model frame.

layout(location = 0) in uvec4 inPos;  // xyz: deformed corner (encoded), w: octahedral normal 2 × u8
layout(location = 1) in uvec4 inAttr; // x: occlusion 0..3
layout(location = 2) in vec4 iRel;    // xyz: anchor - camera
layout(location = 3) in vec4 iAx;     // model x axis (world)
layout(location = 4) in vec4 iAy;     // model y axis (world); z = x × y is up
layout(location = 5) in vec4 iMeta;   // position decoding: xyz origin (m), w scale (m per unit)

layout(push_constant) uniform PC {
    mat4 viewProj;
    vec4 sunDir;
    vec4 target;
    vec4 params;
    vec4 camPos;
} pc;

layout(location = 0) out vec3 vRel;
layout(location = 1) out vec3 vNormal;
layout(location = 2) out vec3 vLocal;  // model-frame position (m): material lookup
layout(location = 3) out vec3 vModelN; // model-frame normal
layout(location = 4) out float vAO;
layout(location = 5) flat out vec3 vUp;

vec3 octDecode(uint e) {
    vec2 f = vec2(float(e & 255u), float(e >> 8)) / 255.0 * 2.0 - 1.0;
    vec3 v = vec3(f, 1.0 - abs(f.x) - abs(f.y));
    float t = max(-v.z, 0.0);
    v.x += v.x >= 0.0 ? -t : t;
    v.y += v.y >= 0.0 ? -t : t;
    return normalize(v);
}

void main() {
    vec3 ax = iAx.xyz, ay = iAy.xyz, up = cross(ax, ay);
    vec3 local = vec3(inPos.xyz) * iMeta.w + iMeta.xyz;
    vec3 rel = iRel.xyz + ax * local.x + ay * local.y + up * local.z;
    vec3 n = octDecode(inPos.w);
    vNormal = ax * n.x + ay * n.y + up * n.z;
    vRel = rel;
    vLocal = local;
    vModelN = n;
    vAO = float(inAttr.x) / 3.0;
    vUp = up;
    gl_Position = pc.viewProj * vec4(rel, 1.0);
}

#version 460
#extension GL_GOOGLE_include_directive : require
// Voxel structures (src/structure.rs, src/city.rs): one greedy mesh per level of detail,
// drawn instanced; each instance is an anchor relative to the camera and a model frame.

layout(location = 0) in uvec4 inPos;  // xyz: corner, in finest voxels of the model box
layout(location = 1) in uvec4 inAttr; // x: normal (±x, ±y, ±z), y: material, z: occlusion 0..3
layout(location = 2) in vec4 iRel;    // xyz: anchor - camera
layout(location = 3) in vec4 iAx;     // model x axis (world)
layout(location = 4) in vec4 iAy;     // model y axis (world); z = x × y is up
layout(location = 5) in vec4 iMeta;   // xyz: model origin (m), w: finest voxel (m)

layout(push_constant) uniform PC {
    mat4 viewProj;
    vec4 sunDir;
    vec4 target;
    vec4 params;
    vec4 camPos;
} pc;

layout(location = 0) out vec3 vRel;
layout(location = 1) out vec3 vNormal;
layout(location = 2) out vec3 vLocal; // model frame (m)
layout(location = 3) flat out uint vMat;
layout(location = 4) out float vAO;
layout(location = 5) flat out vec3 vUp;
layout(location = 6) flat out uint vAxis;

const vec3 AXES[6] = vec3[](vec3(1, 0, 0), vec3(-1, 0, 0), vec3(0, 1, 0), vec3(0, -1, 0), vec3(0, 0, 1), vec3(0, 0, -1));

void main() {
    vec3 ax = iAx.xyz, ay = iAy.xyz, up = cross(ax, ay);
    vec3 local = vec3(inPos.xyz) * iMeta.w + iMeta.xyz;
    vec3 rel = iRel.xyz + ax * local.x + ay * local.y + up * local.z;
    vec3 n = AXES[inAttr.x];
    vNormal = ax * n.x + ay * n.y + up * n.z;
    vRel = rel;
    vLocal = local;
    vMat = inAttr.y;
    vAO = float(inAttr.z) / 3.0;
    vUp = up;
    vAxis = inAttr.x;
    gl_Position = pc.viewProj * vec4(rel, 1.0);
}

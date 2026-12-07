#version 460
// Instanced pine trees: per-vertex mesh data + per-instance position / scale / rotation.

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec2 inNormalOct;
layout(location = 2) in vec2 inUV;
layout(location = 3) in vec4 inMatAO;   // x: material id / 255, y: baked AO
layout(location = 4) in vec4 iPosScale; // xyz: tree base relative to camera, w: scale
layout(location = 5) in vec4 iQuat;     // orientation (local vertical + random yaw)

layout(push_constant) uniform PC {
    mat4 viewProj;
    vec4 sunDir;
    vec4 target;
    vec4 params;
    vec4 camPos;
} pc;

layout(location = 0) out vec3 vRel;
layout(location = 1) out vec3 vNormal;
layout(location = 2) out vec2 vUV;
layout(location = 3) flat out int vMat;
layout(location = 4) out float vAO;
layout(location = 5) out vec3 vUp;

vec3 rotate(vec4 q, vec3 v) {
    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}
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
    vRel = iPosScale.xyz + rotate(iQuat, inPos * iPosScale.w);
    vNormal = rotate(iQuat, octDecode(inNormalOct));
    vUV = inUV;
    vMat = int(inMatAO.x * 255.0 + 0.5);
    vAO = inMatAO.y;
    vUp = rotate(iQuat, vec3(0.0, 1.0, 0.0));
    gl_Position = pc.viewProj * vec4(vRel, 1.0);
}

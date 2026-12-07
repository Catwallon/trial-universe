#version 460
// Instanced rocks: one scanned mesh, per-instance rotation + non-uniform stretch.

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec2 inNormalOct;
layout(location = 2) in vec2 inUV;
layout(location = 3) in vec4 iPosScale; // xyz: position relative to camera, w: scale
layout(location = 4) in vec4 iQuat;
layout(location = 5) in vec4 iStretch;  // xyz: non-uniform stretch (object space)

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
layout(location = 3) out vec3 vUp;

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
    vRel = iPosScale.xyz + rotate(iQuat, inPos * iStretch.xyz * iPosScale.w);
    // Normals of a non-uniformly scaled mesh transform by the inverse scale.
    vNormal = rotate(iQuat, normalize(octDecode(inNormalOct) / iStretch.xyz));
    vUV = inUV;
    vUp = normalize(iPosScale.xyz + pc.camPos.xyz);
    gl_Position = pc.viewProj * vec4(vRel, 1.0);
}

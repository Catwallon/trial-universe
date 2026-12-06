#version 460
// Full-screen triangle; per-vertex view direction in the planet frame. The view is
// rotation-only and the projection reversed-Z infinite, so unprojecting NDC (x, y, 0)
// gives a point at infinity (w = 0): its xyz is the direction, linear in screen space.

layout(push_constant) uniform PC {
    mat4 viewProj;
    vec4 sunDir;
    vec4 target;
    vec4 params;
    vec4 camPos;
} pc;

layout(location = 0) out vec3 vDir;

void main() {
    vec2 ndc = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2) * 2.0 - 1.0;
    vDir = (inverse(pc.viewProj) * vec4(ndc, 0.0, 1.0)).xyz;
    gl_Position = vec4(ndc, 0.0, 1.0);
}

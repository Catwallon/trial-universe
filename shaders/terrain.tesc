#version 460
#extension GL_GOOGLE_include_directive : require
// Tessellation control: real displacement near the camera. Each edge is split so a
// micro-edge covers ~TARGET_PX on screen; the level depends only on the edge's two
// end points, so neighbouring triangles agree (no cracks).

layout(vertices = 3) out;

layout(push_constant) uniform PC {
    mat4 viewProj;
    vec4 sunDir;
    vec4 target;
    vec4 params; // xy: viewport size
    vec4 camPos;
} pc;

layout(location = 0) in vec3 vRel[];
layout(location = 1) in vec3 vNormal[];
layout(location = 2) in vec2 vGrid[];
layout(location = 3) flat in ivec3 vOriginFace[];
layout(location = 4) in float vAlt[];
layout(location = 5) in vec3 vUp[];
layout(location = 6) in float vSlope[];
layout(location = 7) in float vSkirt[];
layout(location = 8) in float vArid[];
layout(location = 9) in float vForest[];

layout(location = 0) out vec3 tRel[];
layout(location = 1) out vec3 tNormal[];
layout(location = 2) out vec2 tGrid[];
layout(location = 3) out ivec3 tOriginFace[];
layout(location = 4) out float tAlt[];
layout(location = 5) out vec3 tUp[];
layout(location = 6) out float tSlope[];
layout(location = 7) out float tSkirt[];
layout(location = 8) out float tArid[];
layout(location = 9) out float tForest[];

#include "common.glsl"

const float TARGET_PX = 10.0;
const float MAX_LEVEL = 24.0;
const float FAR = 12.0; // no displacement beyond (m)

float edgeLevel(vec3 a, vec3 b) {
    // Screen-space length of the edge, from a sphere of its length at its midpoint
    // (view-independent of orientation, symmetric in a/b).
    vec3 m = (a + b) * 0.5;
    float d = max(length(m), 0.01);
    if (d > FAR) return 1.0;
    float px = length(a - b) / d * pc.params.y * 0.78; // ≈ focal length in px (65° fov)
    return clamp(px / TARGET_PX, 1.0, MAX_LEVEL);
}

bool outside(vec4 a, vec4 b, vec4 c) {
    // All three corners beyond the same clip plane (with margin for the displacement).
    vec3 w = vec3(a.w, b.w, c.w) * 1.15 + 0.3;
    return all(lessThan(vec3(a.x, b.x, c.x), -w)) || all(greaterThan(vec3(a.x, b.x, c.x), w))
        || all(lessThan(vec3(a.y, b.y, c.y), -w)) || all(greaterThan(vec3(a.y, b.y, c.y), w))
        || all(lessThan(vec3(a.w, b.w, c.w), vec3(-0.3)));
}

void main() {
    tRel[gl_InvocationID] = vRel[gl_InvocationID];
    tNormal[gl_InvocationID] = vNormal[gl_InvocationID];
    tGrid[gl_InvocationID] = vGrid[gl_InvocationID];
    tOriginFace[gl_InvocationID] = vOriginFace[gl_InvocationID];
    tAlt[gl_InvocationID] = vAlt[gl_InvocationID];
    tUp[gl_InvocationID] = vUp[gl_InvocationID];
    tSlope[gl_InvocationID] = vSlope[gl_InvocationID];
    tSkirt[gl_InvocationID] = vSkirt[gl_InvocationID];
    tArid[gl_InvocationID] = vArid[gl_InvocationID];
    tForest[gl_InvocationID] = vForest[gl_InvocationID];

    if (gl_InvocationID == 0) {
        if (outside(gl_in[0].gl_Position, gl_in[1].gl_Position, gl_in[2].gl_Position)) {
            gl_TessLevelOuter[0] = gl_TessLevelOuter[1] = gl_TessLevelOuter[2] = 0.0; // culled
            gl_TessLevelInner[0] = 0.0;
            return;
        }
        // Only where the relief would show: estimate its on-screen amplitude from the
        // materials at the patch centre (grass: 4 cm, rock: 25 cm).
        vec3 c = (vRel[0] + vRel[1] + vRel[2]) / 3.0;
        vec3 up = normalize(vUp[0] + vUp[1] + vUp[2]);
        int planet = planetOf(vOriginFace[0].z);
        int L0 = 4 * planet;
        vec4 t = vec4((vAlt[0] + vAlt[1] + vAlt[2]) / 3.0 - (planet == EARTH ? pc.params.w : 0.0), (vSlope[0] + vSlope[1] + vSlope[2]) / 3.0,
                      abs(dot(up, POLE)), (vArid[0] + vArid[1] + vArid[2]) / 3.0);
        // Both noise extremes: the boundary wobble can bring rock up to here.
        vec4 dispM = vec4(DISP[L0], DISP[L0 + 1], DISP[L0 + 2], DISP[L0 + 3]);
        float disp = max(dot(surfaceWeights(planet, t, -1.0), dispM), dot(surfaceWeights(planet, t, 1.0), dispM));
        float reliefPx = disp / max(length(c), 0.01) * pc.params.y * 0.78;
        // Skirts (vertical crack fillers below tile borders) are not tessellated.
        if (vSkirt[0] + vSkirt[1] + vSkirt[2] > 0.0 || reliefPx < 2.0) {
            gl_TessLevelOuter[0] = gl_TessLevelOuter[1] = gl_TessLevelOuter[2] = 1.0;
            gl_TessLevelInner[0] = 1.0;
            return;
        }
        float e0 = edgeLevel(vRel[1], vRel[2]);
        float e1 = edgeLevel(vRel[2], vRel[0]);
        float e2 = edgeLevel(vRel[0], vRel[1]);
        gl_TessLevelOuter[0] = e0;
        gl_TessLevelOuter[1] = e1;
        gl_TessLevelOuter[2] = e2;
        gl_TessLevelInner[0] = max(e0, max(e1, e2));
    }
}

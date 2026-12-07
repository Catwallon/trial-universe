#version 460
#extension GL_GOOGLE_include_directive : require
// Tessellation evaluation: displace each micro-vertex along the surface normal by the
// height map of the materials there, blended exactly like the fragment shader does
// (same weights, same height-based blend), so the relief matches the shading.

layout(triangles, equal_spacing, ccw) in;

layout(push_constant) uniform PC {
    mat4 viewProj;
    vec4 sunDir;
    vec4 target;
    vec4 params; // w: sea level
    vec4 camPos;
} pc;

layout(set = 0, binding = 3) uniform sampler2DArray texOrh; // AO, roughness, height

layout(location = 0) in vec3 tRel[];
layout(location = 1) in vec3 tNormal[];
layout(location = 2) in vec2 tGrid[];
layout(location = 3) in ivec3 tOriginFace[];
layout(location = 4) in float tAlt[];
layout(location = 5) in vec3 tUp[];
layout(location = 6) in float tSlope[];
layout(location = 7) in float tSkirt[];
layout(location = 8) in float tArid[];
layout(location = 9) in float tForest[];

layout(location = 0) out vec3 vRel;
layout(location = 1) out vec3 vNormal;
layout(location = 2) out vec2 vGrid;
layout(location = 3) flat out ivec3 vOriginFace;
layout(location = 4) out float vAlt;
layout(location = 5) out vec3 vUp;
layout(location = 6) out float vSlope;
layout(location = 8) out float vArid;
layout(location = 9) out float vForest;
layout(location = 10) out float vDisp; // displacement along vNormal: shadows use the undisplaced surface

#include "common.glsl"

// Same depth bit for bit in the depth prepass and the shading pass (depth EQUAL).
invariant gl_Position;

void main() {
    vec3 b = gl_TessCoord;
    vec3 rel = tRel[0] * b.x + tRel[1] * b.y + tRel[2] * b.z;
    vec3 n = normalize(tNormal[0] * b.x + tNormal[1] * b.y + tNormal[2] * b.z);
    vec2 g = tGrid[0] * b.x + tGrid[1] * b.y + tGrid[2] * b.z;
    float alt = tAlt[0] * b.x + tAlt[1] * b.y + tAlt[2] * b.z;
    vec3 up = normalize(tUp[0] * b.x + tUp[1] * b.y + tUp[2] * b.z);
    float slope = tSlope[0] * b.x + tSlope[1] * b.y + tSlope[2] * b.z;
    ivec3 of = tOriginFace[0];
    float arid = tArid[0] * b.x + tArid[1] * b.y + tArid[2] * b.z;

    float dist = length(rel);
    // Skirt bottoms stay put (their top edge follows the displaced surface).
    float skirt = tSkirt[0] * b.x + tSkirt[1] * b.y + tSkirt[2] * b.z;
    float fade = (1.0 - smoothstep(6.0, 12.0, dist)) * (1.0 - skirt);
    vDisp = 0.0;
    if (fade > 0.0) {
        int planet = planetOf(of.z);
        vec4 t = vec4(alt - (planet == EARTH ? pc.params.w : 0.0), slope, abs(dot(up, POLE)), arid);
        vec4 w = surfaceWeights(planet, t, boundaryNoise(pc.camPos.xyz + rel));
        // Mip level matched to the micro-triangle size (~8 px).
        float micro = dist * 8.0 / (pc.params.y * 0.78);
        vec4 hm = vec4(0.5);
        int L0 = 4 * planet; // first texture layer of this planet
        for (int m = 0; m < 4; m++) {
            if (w[m] <= 0.0) continue;
            float texel = float(PERIOD[L0 + m]) * VOXEL_M / 2048.0;
            float lod = max(log2(micro / texel), 0.0);
            hm[m] = textureLod(texOrh, vec3(matUV(L0 + m, of.xy, g), L0 + m), lod).b;
        }
        w = heightBlend(w, hm);
        float h = dot(w, (hm - 0.5) * vec4(DISP[L0], DISP[L0 + 1], DISP[L0 + 2], DISP[L0 + 3]));
        rel += n * h * fade;
        vDisp = h * fade;
        alt += h * fade;
    }

    vRel = rel;
    vNormal = n;
    vGrid = g;
    vOriginFace = of;
    vAlt = alt;
    vUp = up;
    vSlope = slope;
    vArid = arid;
    vForest = tForest[0] * b.x + tForest[1] * b.y + tForest[2] * b.z;
    gl_Position = pc.viewProj * vec4(rel, 1.0);
}

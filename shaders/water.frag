#version 460
#extension GL_GOOGLE_include_directive : require
// Sea shading: a flat, opaque surface of plain colour, lit by the sun and the sky
// (no waves, reflections, refraction, foam or caustics), hazed by the air in between.

layout(location = 0) in vec3 vRel;  // sea surface, camera-relative
layout(location = 4) in float vAlt; // ground altitude under this lattice point (m)
layout(location = 5) in vec3 vUp;
layout(location = 6) in float vSurface; // < 1 on the skirts hanging below tile edges

layout(push_constant) uniform PC {
    mat4 viewProj;
    vec4 sunDir;
    vec4 target;
    vec4 params; // xy: viewport, w: sea level (m)
    vec4 camPos; // w: planet radius
} pc;

layout(location = 0) out vec4 outColor;

#include "common.glsl"
#define AP_LUT
#define AP_VIEWPORT pc.params.xy
layout(set = 0, binding = 18) uniform sampler3D apIns;
layout(set = 0, binding = 19) uniform sampler3D apTr;
#include "ap.glsl"
#include "atmosphere.glsl"
#include "shadow.glsl"

const vec3 WATER_COLOR = vec3(0.010, 0.045, 0.080);
const vec3 SKY = vec3(0.32, 0.45, 0.68) * 0.7;

void main() {
    vec3 up = normalize(vUp);
    vec3 L = pc.sunDir.xyz;
    vec3 world = pc.camPos.xyz + vRel;
    float camSea = length(pc.camPos.xyz) - pc.camPos.w - pc.params.w; // camera height over the sea

    // Skirts only plug LOD cracks seen from above; from below they would be curtains.
    if (camSea < 0.0 && vSurface < 0.999) discard;

    vec3 sun = SUN_SPACE * sunTransmittance(EARTH_ATMO, world, L);
    float daylight = smoothstep(-0.12, 0.25, dot(up, L));
    float ndl = max(dot(up, L), 0.0);
    float shade = ndl > 0.0 ? sunShadow(vRel, up, L, gl_FragCoord.xy) : 1.0;
    vec3 col = WATER_COLOR * (sun * ndl * shade + SKY * daylight);

    if (camSea >= 0.0) col = aerial(col, pc.camPos.xyz, vRel, EARTH, L, ign(gl_FragCoord.xy));

    col = aces(col);
    // Crosshair (the terrain pass drew it, but the water covers it).
    vec2 c = abs(gl_FragCoord.xy - pc.params.xy * 0.5);
    if ((c.x < 1.0 && c.y < 9.0) || (c.y < 1.0 && c.x < 9.0)) col = vec3(1.0) - col;
    outColor = vec4(col, 1.0);
}

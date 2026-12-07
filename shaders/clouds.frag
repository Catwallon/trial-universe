#version 460
#extension GL_GOOGLE_include_directive : require
// Volumetric clouds (Earth), drawn last over the finished (tone-mapped) frame, blended with
// premultiplied alpha. Along each pixel's view ray, in the planet frame:
//
//   camera ──air── clouds ──air── scene (terrain, water, sky: already in the target)
//
// - Layer from 1.5 to 5 km above sea level, ray-marched up to the scene depth (peaks
//   rise into the clouds). Shape = Perlin-Worley noise carved by a weather field
//   (coverage, cloud type) and a height profile per type (flat stratus, tall cumulus),
//   edges eroded by Worley detail (wispy bases, billowy tops), a finer octave up close.
// - Lighting: light march toward the sun (self-shadowing), dual-lobe Henyey-Greenstein
//   phase (silver lining toward the sun), multiple scattering approximated by octaves
//   (Wrenninge), sky + ground ambient occluded inside the cloud, energy-conserving
//   integration (Hillaire). Sun colour and sky light come from atmosphere.glsl.
// - The air between the camera and the clouds hazes them (aerial perspective at their
//   opacity-weighted distance).
// - Cloud shadows: the blend's destination factor also darkens the ground under them.
//
// The clouds themselves are marched for one pixel in 16 per frame (clouds_march.comp)
// and reconstructed at full resolution (clouds_resolve.comp); this pass composites
// them and adds their shadow on the scene, per pixel.
//
// Output: rgb = cloud light already tone mapped and multiplied by its opacity, a = how
// much of the scene behind is hidden (cloud opacity, shadow).

layout(location = 0) in vec2 vNdc;

layout(set = 0, binding = 0) uniform sampler2D depthTex;
// This frame's resolved clouds: rgb tone-mapped premultiplied light, a opacity.
layout(set = 0, binding = 14) uniform sampler2D cloudNow;

layout(push_constant) uniform PC {
    vec4 right;    // xyz camera right, w tan(half fov x)
    vec4 up;       // xyz camera up, w tan(half fov y)
    vec4 fwd;      // xyz camera forward, w near plane (m)
    vec4 camPos;   // xyz camera (planet frame, m), w time (s)
    vec4 sun;      // xyz sun direction, w cloud coverage offset
    vec4 params;   // xy viewport, z planet radius (sea level), w sea level offset (m)
    vec4 haze;     // x aerosol extinction at sea level (1/m), y its scale height (m)
    vec4 temporal; // x frame index (march pattern)
} pc;

layout(location = 0) out vec4 outColor;

#define HAZE pc.haze // no frame uniforms in this pass
#define AP_LUT
#define AP_VIEWPORT pc.params.xy
layout(set = 0, binding = 4) uniform sampler3D apIns;
layout(set = 0, binding = 5) uniform sampler3D apTr;
#include "ap.glsl"
#include "common.glsl"
#include "atmosphere.glsl"
#include "clouds_lib.glsl"

void main() {
    R = pc.params.z;
    L = normalize(pc.sun.xyz);
    ivec2 px = ivec2(gl_FragCoord.xy);
    float depth = texelFetch(depthTex, px, 0).r;

    vec3 dRaw = pc.fwd.xyz + pc.right.xyz * (vNdc.x * pc.right.w) - pc.up.xyz * (vNdc.y * pc.up.w);
    float dl = length(dRaw);
    vec3 rd = dRaw / dl;
    vec3 ro = pc.camPos.xyz;
    bool isSky = depth <= 0.0;
    float tScene = isSky ? 1e9 : pc.fwd.w / depth * dl;

    // Shadow on the scene: direct sun is most of the ground's light (~80 % of it is
    // shaded); water mostly reflects the sky (~40 %). Fades with the haze in front.
    float keep = 1.0;
    if (!isSky) {
        vec3 p = ro + rd * tScene;
        float s = cloudShadow(p);
        if (s < 0.999) {
            bool water = abs(length(p) - R - pc.params.w) < 1.5;
            vec3 tr = segTransmittance(EARTH_ATMO, ro, p);
            keep = mix(1.0, mix(water ? 0.6 : 0.2, 1.0, s), dot(tr, vec3(0.2126, 0.7152, 0.0722)));
        }
    }

    vec4 cl = texelFetch(cloudNow, px, 0);
    float alpha = cl.a; // cloud opacity
    if (alpha <= 0.001 && keep >= 0.999) discard;
    outColor = vec4(max(cl.rgb, 0.0), 1.0 - (1.0 - alpha) * keep);
}
